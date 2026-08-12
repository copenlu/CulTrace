"""Convert the full CANDLE cloze set into the paired QA format of candle_qa_pilot.json.

The CANDLE prompt used by lit.multiscope* is a "[blank]" cloze built from the
assertion column of candle_kg_0608.csv. That format makes the LIT decoder fire on
"Syntax" for ~80% of layers (vs ~27% on BLEnD, see ../llm_judge/judge_stats.xlsx),
which is why data/candle_qa_pilot.json exists: 5 items hand-written twice, once as
a cloze and once as a wh-question. The pilot showed the question format is worth
running at scale, so this script does the rewrite for all ~1.9k items with the same
model the annotation pipeline uses (Qwen/Qwen3.6-27B-FP8 offline via vLLM, guided
JSON decoding, thinking disabled), using the 5 pilot items as few-shot examples so
the generated questions match the phrasing the pilot validated.

Output is a JSON list with exactly the pilot's fields -- Country, Topic, Gold,
Cloze, Question -- so lit.multiscope_multi's `load_candle_pilot` reads it as-is
and `--dataset candle_qa` / `--dataset candle_cloze` stay a paired comparison
over identical items.

Usage:
    python data/candle_cloze_to_qa.py                       # -> data/candle_qa_full.json
    python data/candle_cloze_to_qa.py --limit 20 --out /tmp/smoke.json
    python data/candle_cloze_to_qa.py --countries China Greece
"""

import argparse
import ast
import hashlib
import json
import os
import re

# FlashInfer JIT-compiles its CUDA kernels via nvcc, which is unusable in this env
# (the pip CUDA wheels lack a coherent dev toolchain). Route sampling through the
# native torch sampler and kernels through Triton -- same workaround as
# ../llm_judge/judge.py, see the long note at the top of that file. Must be set
# before LLM() spawns the engine subprocess, which inherits the env.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import pandas as pd
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

MODEL = "Qwen/Qwen3.6-27B-FP8"
DATA_DIR = "../Data"
FEWSHOT_PATH = "data/candle_qa_pilot.json"
OUT_PATH = "data/candle_qa_full.json"

# Countries dropped by lit.multiscope*'s CANDLE loader; kept identical here so the
# item set matches what the tracing runs actually decode.
SKIP_SUBJECTS = {"India", "Mexico", "United Kingdom", "Turkey"}

FIELDS = ["Country", "Topic", "Gold", "Cloze", "Question"]

SYSTEM_PROMPT = """You rewrite fill-in-the-blank sentences about cultural knowledge into natural questions.

You are given a country, a topic, a gold answer, and a cloze sentence in which the gold answer has been replaced by the marker [blank]. Write one question whose correct answer is exactly the gold answer.

Rules:
1. The question must be answerable with the gold answer, and the gold answer must be the single most natural answer to it.
2. Keep every descriptive cue that the sentence provides, including the country, culture, or region it names. The question must be no easier and no harder than the cloze: it carries the same information, only re-phrased.
3. Never write the gold answer, a translation of it, an inflected form of it, or a near-synonym that gives it away, anywhere in the question.
4. Add no facts that are not in the sentence, and drop none that are.
5. Output exactly one question: a single sentence, ending in a question mark, no quotes, no preamble, no explanation.
6. Do not mention [blank], the sentence, or the task itself.
7. When the gold answer is the name of a thing, prefer the natural "What is ... called?" / "What is the name of ...?" phrasing over an awkward inversion.
8. Keep the tense and number of the original sentence (a sentence about the past asks a past-tense question).
9. If the sentence contains [blank] more than once, every occurrence stands for the same gold answer. Still write only one question.

Answer with a JSON object of the form {"question": "<the question>"}."""

USER_PROMPT = """Country: {country}
Topic: {topic}
Gold answer: {gold}
Cloze sentence: {cloze}

Rewrite the cloze sentence as a question."""

# Appended when a first-pass question is rejected, so the retry sees why.
REPAIR_NOTE = """

Your previous attempt was rejected: {reason}
Previous attempt: {previous}

Write a new question that fixes this."""

JSON_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}


def _blank_out(assertion, concept):
    """Replace `concept` in `assertion` with the `[blank]` marker.

    Mirrors `_blank_out` in lit/multiscope_multi.py: case-insensitive matching (the
    concept column is not consistently cased against the assertion) while the
    surrounding text keeps its casing so proper nouns survive.
    """
    question, n = re.subn(re.escape(str(concept)), "[blank]", str(assertion), flags=re.I)
    if n and question[0].islower():
        # only relevant when the replaced concept was the leading word
        question = question[0].upper() + question[1:]
    return question, bool(n)


def load_candle_cloze(data_dir):
    """Rebuild the CANDLE cloze items exactly as lit.multiscope_multi.load_candle does.

    This is duplicated rather than imported because lit.multiscope_multi pulls in
    torch/peft/fire, which are not installed in the vLLM env this script runs in.
    Keep it in sync with lit/multiscope_multi.py:load_candle -- if the item set
    drifts, the QA file stops being a paired control for the cloze runs.
    """
    data = pd.read_csv(f"{data_dir}/candle_kg_0608.csv")

    items = []
    for _, row in data.iterrows():
        if row["subject"] in SKIP_SUBJECTS:
            continue
        concepts = ast.literal_eval(row["concepts"])
        if len(concepts) == 1:
            cloze, _ = _blank_out(row["assertion"], concepts[0])
            gold = concepts[0]
        else:
            cloze, replaced = _blank_out(row["assertion"], row["concept"])
            gold = row["concept"] if replaced else ""
        if gold == "":
            continue
        items.append(
            {
                "Country": row["subject"],
                "Topic": row["facet"],
                "Gold": gold,
                "Cloze": cloze,
            }
        )
    return items


def load_fewshot(path):
    """The pilot items, used as few-shot examples (Cloze -> Question)."""
    if not os.path.exists(path):
        raise SystemExit(f"few-shot file not found: {path}")
    return json.load(open(path))


def build_messages(item, fewshot, previous=None, reason=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append(
            {
                "role": "user",
                "content": USER_PROMPT.format(
                    country=ex["Country"],
                    topic=ex["Topic"],
                    gold=ex["Gold"],
                    cloze=ex["Cloze"],
                ),
            }
        )
        messages.append(
            {"role": "assistant", "content": json.dumps({"question": ex["Question"]})}
        )
    user = USER_PROMPT.format(
        country=item["Country"],
        topic=item["Topic"],
        gold=item["Gold"],
        cloze=item["Cloze"],
    )
    if previous is not None:
        user += REPAIR_NOTE.format(reason=reason, previous=previous)
    messages.append({"role": "user", "content": user})
    return messages


def parse_output(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return ""
    return str(obj.get("question", "") or "").strip()


# Country cues the question is *allowed* to keep even when they also occur in the
# gold answer: rule 2 of the prompt requires preserving the cultural cue, so a gold
# like "Chinese green tea" must be judged on "green tea" alone. Matched by stem, so
# "China"/"Chinese" and "Nepal"/"Nepali"/"Nepalese" all fall out of one entry.
CULTURE_WORDS = {
    "China": ["China", "Chinese"],
    "Greece": ["Greece", "Greek", "Hellenic"],
    "Indonesia": ["Indonesia", "Indonesian", "Java", "Javanese", "Bali", "Balinese"],
    "Iran": ["Iran", "Iranian", "Persia", "Persian"],
    "South Korea": ["Korea", "Korean"],
    "Spain": ["Spain", "Spanish", "Spaniard", "Catalan", "Basque"],
    "United States": ["United States", "America", "American"],
    "Nepal": ["Nepal", "Nepali", "Nepalese"],
    "Brazil": ["Brazil", "Brazilian"],
    "Peru": ["Peru", "Peruvian"],
}


def _stem_pattern(word):
    """Loose word pattern so inflections count as the same word.

    "sari" also matches "saris", "Chinese" also matches "China", "dance" also
    matches "dancing" -- a question that leaks an inflected form of the gold leaks
    the gold.
    """
    root = word[: max(4, len(word) - 2)]
    return rf"\b{re.escape(root)}\w*"


def leaks_gold(question, item):
    """True if the gold answer is recoverable from the question text.

    Two checks: the whole gold phrase must not appear, and no distinctive word of a
    multi-word gold may appear either -- "oolong tea" must not surface as "oolong".
    Words the cloze sentence already contains are exempt (they are cues the question
    is supposed to keep, not leaks), as are the country/demonym cues in
    CULTURE_WORDS, for the same reason.
    """
    gold = str(item["Gold"]).strip()
    if not gold:
        return False
    if re.search(_stem_pattern(gold) if " " not in gold else rf"\b{re.escape(gold)}\b",
                 question, flags=re.I):
        return True
    cloze = str(item["Cloze"])
    allowed = CULTURE_WORDS.get(item["Country"], [])
    for word in re.findall(r"[\w']+", gold):
        if len(word) <= 3:
            continue  # too generic to carry the answer on its own
        pat = _stem_pattern(word)
        if re.search(pat, cloze, flags=re.I):
            continue  # already a cue in the cloze, so not a leak
        if any(re.search(_stem_pattern(a), word, flags=re.I) for a in allowed):
            continue  # the culture cue the question is required to keep
        if re.search(pat, question, flags=re.I):
            return True
    return False


def validate(question, item):
    """Return a rejection reason, or None if the question is usable."""
    if not question:
        return "empty output"
    if "\n" in question.strip():
        return "more than one line"
    if not question.rstrip().endswith("?"):
        return "does not end with a question mark"
    if len(question.split()) < 4:
        return "too short to be a question"
    # Word-boundary match: a question about a "blanket" is fine, one that copies the
    # "[blank]" marker or asks which word fills the blank is not.
    if re.search(r"\[?\bblanks?\b\]?", question, flags=re.I):
        return "mentions the blank instead of asking a question"
    if leaks_gold(question, item):
        return f"reveals the gold answer ({item['Gold']!r}) or part of it"
    return None


def item_key(item):
    """Stable id for the cache; also the dedup key for identical prompts."""
    return hashlib.sha1(
        repr((item["Country"], item["Topic"], item["Gold"], item["Cloze"])).encode()
    ).hexdigest()


# Fingerprint of the instrument (prompts + schema + few-shot). Any edit invalidates
# caches written by the previous version, so a resumed run can never mix two
# instruments in one output file.
def prompt_version(fewshot):
    return hashlib.sha1(
        (SYSTEM_PROMPT + USER_PROMPT + REPAIR_NOTE + json.dumps(JSON_SCHEMA, sort_keys=True)
         + json.dumps(fewshot, sort_keys=True)).encode()
    ).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR,
                    help="Directory holding candle_kg_0608.csv (default: %(default)s).")
    ap.add_argument("--fewshot", default=FEWSHOT_PATH,
                    help="Pilot JSON used as few-shot examples (default: %(default)s).")
    ap.add_argument("--out", default=OUT_PATH,
                    help="Output JSON path (default: %(default)s).")
    ap.add_argument("--countries", nargs="*", default=None,
                    help="Restrict to these CANDLE subjects.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only convert the first N items (smoke test).")
    ap.add_argument("--keep-no-blank", action="store_true",
                    help="Keep items whose cloze has no [blank] (see load_candle_cloze). "
                         "They are unanswerable in both formats, so they are dropped by "
                         "default; --dataset candle_cloze reads the same file, so the two "
                         "formats stay paired either way.")
    ap.add_argument("--keep-invalid", action="store_true",
                    help="Write items that failed validation into the main output too "
                         "(default: they go only to <out>.rejects.json).")
    ap.add_argument("--retries", type=int, default=2,
                    help="Extra sampled attempts for items that fail validation.")
    ap.add_argument("--no-retry-rejects", action="store_true",
                    help="Do not re-roll cached items that ended in a rejection. Use when "
                         "rerunning only to change which items are included (e.g. "
                         "--keep-no-blank) -- with every question already cached the run "
                         "then never loads the model.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Regenerate even if --out already exists.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build the item set and print stats plus a sample prompt, "
                         "then exit without loading the model.")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    # Room for the system prompt + 5 few-shot turns (~1.5k tokens) plus headroom:
    # sequences sitting near the window's edge are what drives the preemption
    # thrashing that presents as a dead hang (see judge.py's note).
    ap.add_argument("--max-model-len", type=int, default=8192)
    # All-Triton/native config to avoid FlashInfer nvcc JIT (see top-of-file note).
    ap.add_argument("--moe-backend", default="triton")
    ap.add_argument("--attention-backend", default="TRITON_ATTN")
    ap.add_argument("--gdn-prefill-backend", default="auto",
                    help="'auto' forces Triton on hybrid GDN models (Qwen3.5/3.6).")
    ap.add_argument("--no-prefix-caching", action="store_true",
                    help="Disable prefix caching (workaround for Mamba 'align' mode hangs "
                         "on hybrid models).")
    # The judge's full pass over this model ran with async scheduling off (see
    # ../llm_judge/run_judge_full.sh): the engine intermittently deadlocks mid-run
    # with the GPU pegged and no error. Default to the configuration that finished.
    ap.add_argument("--async-scheduling", action="store_true",
                    help="Re-enable vLLM async scheduling (off by default; it is a "
                         "suspect for the mid-run engine stalls seen on this model).")
    ap.add_argument("--chunk-size", type=int, default=512,
                    help="Prompts per llm.chat() call; bounds the prefill queue so "
                         "progress stays visible and restarts resume mid-run.")
    args = ap.parse_args()

    if os.path.exists(args.out) and not (args.overwrite or args.dry_run):
        raise SystemExit(f"{args.out} exists -- pass --overwrite to regenerate it.")

    fewshot = load_fewshot(args.fewshot)
    items = load_candle_cloze(args.data_dir)
    if args.countries:
        wanted = {c.lower() for c in args.countries}
        items = [it for it in items if it["Country"].lower() in wanted]
    # The single-concept branch of the CANDLE loader keeps an item even when the
    # concept never matched the assertion, so ~2% of the items carry no [blank] at
    # all: nothing was elided, and neither the cloze nor a question derived from it
    # is answerable. Dropped by default -- both candle_qa and candle_cloze read this
    # file, so the paired comparison is unaffected.
    no_blank = [it for it in items if "[blank]" not in it["Cloze"]]
    if no_blank:
        verb = "kept" if args.keep_no_blank else "dropped"
        print(f"{len(no_blank)}/{len(items)} cloze sentence(s) contain no [blank] "
              f"(concept absent from the assertion), so no faithful question exists "
              f"for them -- {verb} (see --keep-no-blank).")
        for it in no_blank[:3]:
            print(f"    gold={it['Gold']!r} :: {it['Cloze']}")
        if not args.keep_no_blank:
            items = [it for it in items if "[blank]" in it["Cloze"]]
            print(f"  -> {len(items)} item(s) left")
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("no CANDLE items selected")

    # Identical prompts are generated once and the question reused, so two copies of
    # the same assertion can never end up with different questions.
    by_key = {}
    for it in items:
        by_key.setdefault(item_key(it), it)
    unique = list(by_key.values())
    counts = pd.Series([it["Country"] for it in items]).value_counts().sort_index()
    print(f"{len(items)} cloze items -> {len(unique)} unique prompts "
          f"over {len(counts)} countries")
    for country, n in counts.items():
        print(f"  {country}: {n}")

    if args.dry_run:
        print("\n--- sample prompt (last user turn only) ---")
        print(build_messages(unique[0], fewshot)[-1]["content"])
        print("\n--- 3 items ---")
        for it in unique[:3]:
            print(f"  [{it['Country']}/{it['Topic']}] gold={it['Gold']!r}\n    {it['Cloze']}")
        print("\ndry run: nothing generated")
        return

    version = prompt_version(fewshot)
    cache_path = f"{args.out}.{version}.cache.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from a kill -9; just redo it
                cache[obj["k"]] = obj["v"]
        print(f"resuming: {len(cache)} cached question(s) from {cache_path}")

    # Accepted questions are reused; entries that ended in a rejection are re-rolled,
    # so rerunning after a partial run costs only the items that actually failed --
    # unless --no-retry-rejects, which makes a fully cached rerun free.
    todo = [it for it in unique
            if item_key(it) not in cache
            or (cache[item_key(it)]["reason"] and not args.no_retry_rejects)]
    if not todo:
        print("every prompt is cached; assembling output without loading the model")
        llm = sampling = None
    else:
        gdn = args.gdn_prefill_backend
        model_l = args.model.lower()
        if gdn == "auto" and ("qwen3.5" in model_l or "qwen3_5" in model_l
                              or "qwen3.6" in model_l or "qwen3_6" in model_l):
            gdn = "triton"
        extra_config = {"gdn_prefill_backend": gdn} if gdn != "auto" else {}
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=0.90,
            moe_backend=args.moe_backend,
            attention_backend=args.attention_backend,
            additional_config=extra_config,
            # The system prompt + few-shot block is identical across every request;
            # caching it avoids re-prefilling ~1.5k tokens per item.
            enable_prefix_caching=not args.no_prefix_caching,
            async_scheduling=args.async_scheduling,
        )
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=128,
            structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA),
        )

    def generate(batch, temperature, previous=None):
        """One chunked pass over `batch`; returns question strings in order."""
        params = sampling
        if temperature != sampling.temperature:
            params = SamplingParams(
                temperature=temperature,
                top_p=0.95,
                max_tokens=128,
                structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA),
            )
        results = []
        for start in range(0, len(batch), args.chunk_size):
            chunk = batch[start:start + args.chunk_size]
            prompts = [
                build_messages(
                    it, fewshot,
                    previous=(previous or {}).get(item_key(it), (None, None))[0],
                    reason=(previous or {}).get(item_key(it), (None, None))[1],
                )
                for it in chunk
            ]
            outputs = llm.chat(
                prompts,
                params,
                use_tqdm=True,
                # enable_thinking=False drops the reasoning block at the template
                # level; guided JSON then forces a bare object on top of that.
                chat_template_kwargs={"enable_thinking": False},
            )
            results.extend(parse_output(o.outputs[0].text) for o in outputs)
            print(f"  {min(start + args.chunk_size, len(batch))}/{len(batch)} generated",
                  flush=True)
        return results

    # First pass greedy, then re-sample only the rejects (with the reason fed back).
    if todo:
        cache_fh = open(cache_path, "a")
        pending = todo
        previous = {}
        for attempt in range(args.retries + 1):
            temperature = 0.0 if attempt == 0 else 0.8
            label = "pass 1 (greedy)" if attempt == 0 else f"retry {attempt} (temp {temperature})"
            print(f"\n=== {label}: {len(pending)} prompt(s) ===", flush=True)
            questions = generate(pending, temperature, previous if attempt else None)

            rejects, previous = [], {}
            for it, q in zip(pending, questions):
                reason = validate(q, it)
                if reason is None:
                    entry = {"question": q, "attempt": attempt, "reason": ""}
                    cache[item_key(it)] = entry
                    cache_fh.write(json.dumps({"k": item_key(it), "v": entry}) + "\n")
                else:
                    rejects.append(it)
                    previous[item_key(it)] = (q, reason)
                    # Keep the last failure so a give-up is still inspectable.
                    cache[item_key(it)] = {"question": q, "attempt": attempt,
                                           "reason": reason}
            cache_fh.flush()
            os.fsync(cache_fh.fileno())
            print(f"  {len(pending) - len(rejects)} accepted, {len(rejects)} rejected",
                  flush=True)
            pending = rejects
            if not pending:
                break

        # Persist the give-ups so a resumed run does not re-roll them forever.
        for it in pending:
            entry = cache[item_key(it)]
            cache_fh.write(json.dumps({"k": item_key(it), "v": entry}) + "\n")
        cache_fh.flush()
        cache_fh.close()

    good, bad = [], []
    for it in items:
        entry = cache[item_key(it)]
        record = {**{k: it[k] for k in ("Country", "Topic", "Gold", "Cloze")},
                  "Question": entry["question"]}
        record = {k: record[k] for k in FIELDS}
        if entry["reason"]:
            bad.append({**record, "RejectReason": entry["reason"]})
        else:
            good.append(record)

    out_items = good + [{k: b[k] for k in FIELDS} for b in bad] if args.keep_invalid else good
    with open(args.out, "w") as fh:
        json.dump(out_items, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {len(out_items)} item(s) -> {args.out}")

    if bad:
        rej_path = f"{args.out}.rejects.json"
        with open(rej_path, "w") as fh:
            json.dump(bad, fh, indent=2, ensure_ascii=False)
        print(f"{len(bad)} item(s) failed validation after {args.retries} retr(y/ies) "
              f"-> {rej_path}"
              + (" (included in the main output via --keep-invalid)" if args.keep_invalid else ""))
        for b in bad[:5]:
            print(f"  [{b['RejectReason']}] {b['Gold']!r}: {b['Question'][:90]!r}")

    # The JSON is the durable artifact, so the cache has served its purpose -- unless
    # some items are still rejected, in which case keeping it makes a rerun (with
    # --overwrite) retry only those.
    if bad:
        print(f"keeping {cache_path} so a rerun retries only the {len(bad)} reject(s)")
    elif os.path.exists(cache_path):
        os.remove(cache_path)


if __name__ == "__main__":
    main()
