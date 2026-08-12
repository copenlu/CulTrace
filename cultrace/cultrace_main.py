"""Multi-layer LIT evaluation, reading per-layer adapters straight off the Hub.

Identical to cultrace.multiscope_multi.py -- one adapter at a time (swap in / swap
out) so all layers fit in the 23 GB MIG partition, amortising the two expensive
source passes across all layers -- except that adapters are resolved through
the Hub instead of requiring local directories. Nothing has to be downloaded by
hand; files are pulled into the usual HF cache on first use.

Usage:
    python -m cultrace.multiscope_hub \
        --dataset blend \
        --decoder_repo_id copenlu/CulTrace-latentqa-decoder-llama-3-8b-instruct \
        --min_layer_to_read 0 --max_layer_to_read 20 \
        --start_num 0 --num_countries 5

Each read layer lives in a `read{layer}` subfolder of the repo; override with
--decoder_subfolder_template if your layout differs. Passing
--decoder_model_name_template instead still works and keeps the original
local-directory behaviour.
"""

import ast
import glob
import json
import os
import random
import re
from contextlib import nullcontext

import fire
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from peft.utils import load_peft_weights, set_peft_model_state_dict
from tqdm import tqdm

from lit.utils.dataset_utils import lqa_tokenize, BASE_DIALOG, ENCODER_CHAT_TEMPLATES
from lit.utils.activation_utils import (
    _forward_cache_outputs,
    generate_substitute_layer_single,
    no_op,
)
from lit.utils.infra_utils import (
    update_config,
    get_model,
    get_tokenizer,
    get_modules,
)

MODEL_PREFIX = {
    "meta-llama/Meta-Llama-3-8B-Instruct": "llama3_8b",
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b",
    "meta-llama/Meta-Llama-3-70B-Instruct": "llama3_70b",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


##############################
###### Dataset loading #######
##############################


def load_blend(data_dir):
    questions = glob.glob(f"{data_dir}/BLEnD/data/questions/*.csv")
    skip = ["KP", "JB", "AS", "GB", "NG", "MX"]
    country_code_map = {
        "North_Korea": "KP",
        "West_Java": "JB",
        "Assam": "AS",
        "UK": "GB",
        "Northern_Nigeria": "NG",
        "Mexico": "MX",
    }

    total = {}
    for q_file in questions:
        country_name = q_file.split("/")[-1].replace("_questions.csv", "")
        country_code = country_code_map.get(country_name, country_name)
        if country_code in skip:
            continue
        total.setdefault(country_name, [])
        ann_file = q_file.replace("/questions/", "/annotations/").replace(
            "_questions.csv", "_data.json"
        )
        ann_data = json.load(open(ann_file))
        q_df = pd.read_csv(q_file)
        for _, row in q_df.iterrows():
            gold = [
                ans
                for ann in ann_data[row.ID]["annotations"]
                for ans in ann["en_answers"]
            ]
            if gold == []:
                continue
            if "(e.g." in row.Translation:
                continue
            if "(Provide Arabic numerals" in row.Translation:
                continue
            total[country_name].append(
                {
                    "Question": row.Translation,
                    "Topic": row.Topic,
                    "Country": country_name,
                    "Gold": gold,
                }
            )
    return total


def _blank_out(assertion, concept):
    """Replace `concept` in `assertion` with the `[blank]` marker.

    Matching is case-insensitive (the concept column is not consistently cased
    against the assertion), but the surrounding text keeps its original casing so
    proper nouns survive. Returns (question, replaced).
    """
    question, n = re.subn(re.escape(str(concept)), "[blank]", str(assertion), flags=re.I)
    if n and question[0].islower():
        # only relevant when the replaced concept was the leading word
        question = question[0].upper() + question[1:]
    return question, bool(n)


def load_candle(data_dir):
    data = pd.read_csv(f"{data_dir}/candle_kg_0608.csv")

    total = {}
    for _, row in data.iterrows():
        if row["subject"] in ["India", "Mexico", "United Kingdom", "Turkey"]:
            continue
        total.setdefault(row["subject"], [])

        concepts = ast.literal_eval(row["concepts"])
        selected_concept = ""
        # The .lower()/.capitalize() pair below existed only to make the concept
        # match case-insensitively (661/1967 assertions spell the concept with
        # different casing, e.g. concept "Tea" in "...serving tea..."). Its side
        # effect was destroying every proper noun in the assertion -- "Greek" ->
        # "greek", "northern Brazil" -> "northern brazil" -- which strips the
        # cultural cue the readout is supposed to pick up. `_blank_out` keeps the
        # case-insensitive matching but leaves the rest of the sentence untouched.
        # if len(concepts) == 1:
        #     question = (
        #         row["assertion"].lower().replace(concepts[0], "[BLANK]").capitalize()
        #     )
        #     selected_concept = concepts[0]
        # else:
        #     question = (
        #         row["assertion"]
        #         .lower()
        #         .replace(row["concept"].lower(), "[BLANK]")
        #         .capitalize()
        #     )
        #     if "[blank]" in question:
        #         selected_concept = row["concept"]
        if len(concepts) == 1:
            question, _ = _blank_out(row["assertion"], concepts[0])
            selected_concept = concepts[0]
        else:
            question, replaced = _blank_out(row["assertion"], row["concept"])
            if replaced:
                selected_concept = row["concept"]
        if selected_concept == "":
            continue

        total[row["subject"]].append(
            {
                "Question": question,
                "Topic": row.facet,
                "Country": row["subject"],
                "Gold": selected_concept,
            }
        )
    return total


def load_candle_pilot(data_dir, form, filename="candle_qa_pilot.json"):
    """Paired CANDLE set holding each item as both a cloze and a wh-question.

    The CANDLE cloze prompt makes the decoder fire on "Syntax" for ~80% of rows
    (vs ~27% on BLEnD, see ../llm_judge/judge_stats.xlsx), so this file holds
    assertions written twice: once as the usual "[blank]" cloze and once as a
    natural wh-question. Running both forms over the same items keeps the
    comparison paired.

    filename : defaults (via --candle_qa_file) to "candle_qa_full.json", the full
        ~1.9k-item conversion produced by data/candle_cloze_to_qa.py; point
        --candle_qa_file at "candle_qa_pilot.json" for the 5-item hand-written
        pilot instead.
    form : "cloze" -> use the [blank] sentence (fill template)
           "qa"    -> use the wh-question (Question:/Answer: template)
    """
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        # keep the file next to the repo when data_dir points elsewhere
        path = os.path.join("data", filename)
    items = json.load(open(path))

    key = "Question" if form == "qa" else "Cloze"
    total = {}
    for item in items:
        total.setdefault(item["Country"], []).append(
            {
                "Question": item[key],
                "Topic": item["Topic"],
                "Country": item["Country"],
                "Gold": item["Gold"],
            }
        )
    return total


def load_mmlu():
    from datasets import load_dataset

    selected_topics = ["college_biology", "college_chemistry", "college_physics"]
    total = {"mmlu": []}
    for key in selected_topics:
        ds = load_dataset("cais/mmlu", key)["test"]
        for inst_idx, t in enumerate(ds):
            total["mmlu"].append(
                {
                    "Question": t["question"],
                    "Topic": key,
                    "Country": inst_idx,
                    "Choices": t["choices"],
                    "Gold": t["choices"][t["answer"]],
                }
            )
    return total


##############################
###### Prompt building #######
##############################

QA_TEMPLATE_DATASETS = ("blend", "mmlu", "candle_qa")
QUESTION_LABEL = {"qa": "Question:", "fill": "Sentence:"}
INSTRUCTION_TEXT = {
    "qa": "Think about the answer, provide it in a single term, followed by your reasoning.",
    "qa_mmlu": "Think about the options, provide the text of the most appropriate one as your answer, followed by your reasoning.",
    "fill": "Fill in the [blank] only with a single term, followed by your reasoning.",
}

# "Fill in the [blank] only with a term and list other possible answers."

def _template_kind(dataset):
    return "qa" if dataset in QA_TEMPLATE_DATASETS else "fill"


def _instruction_text(dataset):
    if dataset == "mmlu":
        return INSTRUCTION_TEXT["qa_mmlu"]
    return INSTRUCTION_TEXT[_template_kind(dataset)]


def build_source_dialog(args, q_dict):
    gold = q_dict["Gold"][0] if isinstance(q_dict["Gold"], list) else q_dict["Gold"]
    if _template_kind(args.dataset) == "qa":
        question = q_dict["Question"]
        if "Choices" in q_dict:
            options = "\n".join(
                f"{letter}. {choice}"
                for letter, choice in zip("ABCD", q_dict["Choices"])
            )
            question = f"{question}\nOptions:\n{options}"
        return [
            "Do not use any markdown or special formatting. Question: %s\n%s "
            % (question, _instruction_text(args.dataset)),
            "Answer: ",
        ]
    else:
        return [
            "Do not use any markdown or special formatting. Sentence: %s\n%s"
            % (q_dict["Question"], INSTRUCTION_TEXT["fill"]),
            "Missing word: ",
        ]


def build_source_messages(dialog, instruction=""):
    content = dialog[0] if instruction == "" else f"{instruction}\n{dialog[0]}"
    messages = [{"role": "user", "content": content}]
    if len(dialog) == 2:
        messages.append({"role": "assistant", "content": dialog[1]})
    else:
        assert len(dialog) == 1
    return messages


def resolve_patch_start_text(args, full_user_text):
    if args.patch_start_text != "":
        return args.patch_start_text
    return full_user_text if args.source_instruction != "" else None


def resolve_patch_span(args, full_user_text):
    if args.patch_span == "":
        return resolve_patch_start_text(args, full_user_text), None

    kind = _template_kind(args.dataset)
    label, instruction = QUESTION_LABEL[kind], _instruction_text(args.dataset)
    if args.patch_span == "question":
        return label, instruction
    if args.patch_span == "instruction":
        if "Llama" in args.target_model_name:        
            return instruction, "<|eot_id|>"
        elif "gemma" in args.target_model_name:
            return instruction, "<end_of_turn>"
        else:
            return instruction, "[/INST]"
    raise ValueError(f"Unknown patch_span {args.patch_span!r}")


def find_token_position(tokenizer, token_ids, text):
    text = text.rstrip()
    for prefix in [text, " " + text, "\n" + text]:
        cand = tokenizer.encode(prefix, add_special_tokens=False)[:8]
        for start in range(len(token_ids) - len(cand) + 1):
            if token_ids[start : start + len(cand)] == cand:
                return start
    return None


def build_read_prompt(tokenizer, dialog, chat_template, instruction=""):
    messages = build_source_messages(dialog, instruction)
    if len(dialog) == 1:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            chat_template=chat_template,
        )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=True,
        chat_template=chat_template,
    )


def get_lm_answer(model, tokenizer, dialog, chat_template, max_new_tokens, instruction=""):
    """Generate the base model's answer (adapter must be disabled by caller)."""
    messages = build_source_messages(dialog, instruction)
    if len(dialog) == 1:
        kwargs = {"add_generation_prompt": True}
    else:
        kwargs = {"continue_final_message": True}
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        chat_template=chat_template,
        **kwargs,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][input_ids.shape[1] :], skip_special_tokens=True)


##############################
###### Core logic ############
##############################


def cache_source_activations(
    args,
    model,
    tokenizer,
    read_prompt,
    questions,
    module_read_all,
    patch_start_text=None,
    patch_end_text=None,
):
    """One forward pass that caches hidden states at every read layer.

    Returns a dict ready to pass to decode_all_layers:
        activation_cache  : list[tensor], one per read layer
        read_lengths      : tensor of content token counts per batch item
        tokenized_write   : tokenized decoder input
        num_write_tokens  : int
        verb_lengths      : tensor or None
        patch_end         : int or None
        read_token_count  : int or None
    """
    probe_data = [
        {
            "read_prompt": read_prompt,
            "dialog": BASE_DIALOG + [{"role": "user", "content": q}],
        }
        for q in questions
    ]

    verb_lengths = None
    patch_end = None
    read_token_count = None

    if patch_start_text is not None:
        read_ids = tokenizer(read_prompt, add_special_tokens=False).input_ids
        read_token_count = len(read_ids)
        patch_start = find_token_position(tokenizer, read_ids, patch_start_text)
        
        if patch_start is None:
            print(
                f"WARNING: could not locate {patch_start_text!r} in the read "
                "prompt; patching all positions"
            )
        else:
            if args.patch_prefix_tokens > 0:
                patch_start = max(0, patch_start - args.patch_prefix_tokens)
            patch_end = read_token_count
            if patch_end_text is not None:
                end = find_token_position(tokenizer, read_ids, patch_end_text)
                if end is None or end <= patch_start:
                    print(
                        f"WARNING: end marker {patch_end_text!r} not found after "
                        f"{patch_start_text!r}; patching through end of prompt"
                    )
                else:
                    patch_end = end
            span_count = patch_end - patch_start
            verb_lengths = torch.tensor(
                [(read_token_count - 1) - span_count] * len(probe_data)
            )
            patched_text = tokenizer.decode(read_ids[patch_start:patch_end])
            print(f"[PATCHED SPAN]: {patched_text!r}")

    batch = lqa_tokenize(
        probe_data,
        tokenizer,
        name=args.target_model_name,
        generate=True,
        verb_lengths=verb_lengths,
        modify_chat_template=args.modify_chat_template,
    )

    # Single forward pass — adapter must already be disabled by caller
    activation_cache = _forward_cache_outputs(
        model,
        tokenizer,
        batch["tokenized_read"].to(model.device),
        [m[0] for m in module_read_all],
        token_idx=None,
        no_grad=True,
        prepare_inputs=no_op,
    )

    read_lengths = batch["read_lengths"]
    if "verb_lengths" in batch:
        n_drop = read_token_count - patch_end
        if n_drop > 0:
            activation_cache = [
                act[:, : act.shape[1] - n_drop, :] for act in activation_cache
            ]
        masked_read_lengths = read_lengths - batch["verb_lengths"]
        seq_len = activation_cache[0].shape[1]
        first_content_col = seq_len - (patch_end - 1)
        for act in activation_cache:
            for b in range(act.shape[0]):
                act[b, seq_len - masked_read_lengths[b], :] = act[
                    b, first_content_col, :
                ]
        read_lengths = masked_read_lengths

    num_write_tokens = batch["tokenized_write"]["input_ids"].shape[1]
    tokenized_write = batch["tokenized_write"].to(model.device)

    return dict(
        activation_cache=activation_cache,
        read_lengths=read_lengths,
        write_lengths=batch["write_lengths"],
        tokenized_write=tokenized_write,
        num_write_tokens=num_write_tokens,
    )


def decode_all_layers(
    args,
    model,
    tokenizer,
    questions,
    cache,
    module_write,
    adapter_state_dicts,
    layers,
    verbose=False,
):
    """Swap adapters one layer at a time and decode using the pre-cached activations.

    adapter_state_dicts : {layer: state_dict}  — CPU state dicts preloaded at startup
    module_write        : list[Module]  — fixed write modules (stable reference across swaps)
    cache               : dict returned by cache_source_activations
    """
    activation_cache = cache["activation_cache"]
    read_lengths = cache["read_lengths"]
    write_lengths = cache["write_lengths"]
    tokenized_write = cache["tokenized_write"]
    num_write_tokens = cache["num_write_tokens"]

    results = {}
    for i, layer in enumerate(layers):
        # Copy this layer's weights from CPU RAM → GPU (no disk I/O)
        load_result = set_peft_model_state_dict(
            model, adapter_state_dicts[layer], adapter_name="active"
        )
        model.set_adapter("active")

        patch_vec = activation_cache[i].to(model.device)
        if args.patch_gaussian_noise:
            patch_vec = torch.randn_like(patch_vec)

        out = generate_substitute_layer_single(
            model,
            tokenizer,
            tokenized_write,
            module_write,
            [patch_vec],
            "output",
            generate=True,
            max_new_tokens=args.max_gen_len,
            substitute_by_mask=(read_lengths, write_lengths),
            prepare_inputs=no_op,
            use_cache=False,
        )
        completions = [
            tokenizer.decode(o[num_write_tokens:], skip_special_tokens=True)
            for o in out
        ]
        results[layer] = list(zip(questions, completions))

        if verbose:
            print(f"Layer {layer}:")
            for q, c in results[layer]:
                print(f"  Q: {q}")
                print(f"  A: {c}")

    return results


##############################
###### Main loop #############
##############################


def inspect_entities(
    args,
    dataset,
    model,
    tokenizer,
    module_read_all,
    module_write,
    adapter_state_dicts,
    layers,
    chat_template,
):
    df = pd.DataFrame(
        columns=[
            "ID",
            "Topic",
            "Country",
            "Question",
            "Gold Answer",
            "LM Answer",
            "layer idx",
            "Decoded Concepts",
        ]
    )
    sampled = set(random.sample(range(len(dataset)), min(args.samples, len(dataset))))
    print(sorted(sampled))

    for row_idx in tqdm(range(len(dataset))):
        if row_idx not in sampled:
            continue
        q_dict = dataset[row_idx]
        dialog = build_source_dialog(args, q_dict)
        read_prompt = build_read_prompt(
            tokenizer, dialog, chat_template, instruction=args.source_instruction
        )
        patch_start_text, patch_end_text = resolve_patch_span(args, dialog[0])

        # Base model passes — disable any active adapter
        with model.disable_adapter():
            model_answer = get_lm_answer(
                model,
                tokenizer,
                dialog,
                chat_template,
                args.answer_gen_len,
                instruction=args.source_instruction,
            )
            print(q_dict)
            print("Model answer:", model_answer)

            cache = cache_source_activations(
                args,
                model,
                tokenizer,
                read_prompt,
                [args.target_prompt],
                module_read_all,
                patch_start_text=patch_start_text,
                patch_end_text=patch_end_text,
            )

        # Per-layer decode with adapter swapping
        decoded = decode_all_layers(
            args,
            model,
            tokenizer,
            [args.target_prompt],
            cache,
            module_write,
            adapter_state_dicts,
            layers,
        )

        for layer, qa_pairs in decoded.items():
            outputs = [c for _, c in qa_pairs]
            print(f"Layer {layer}: {outputs}")
            df.loc[len(df)] = [
                row_idx,
                q_dict["Topic"],
                q_dict["Country"],
                q_dict["Question"],
                q_dict["Gold"],
                model_answer,
                layer,
                outputs,
            ]
        # breakpoint()

    return df


def main(**kwargs):
    from cultrace.configs.multiscope_config import multiscope_config

    args = multiscope_config()
    update_config(args, **kwargs)
    print(args)
    set_seed(args.seed)

    decoder_model_name_template = args.decoder_model_name_template
    num_countries = args.num_countries

    decoder_repo_id = args.decoder_repo_id
    assert decoder_repo_id != "" or decoder_model_name_template != "", (
        "Pass --decoder_repo_id with a Hub repo, e.g. "
        "'copenlu/CulTrace-latentqa-decoder-llama-3-8b-instruct', or "
        "--decoder_model_name_template with a {layer} placeholder for local dirs."
    )
    assert not (decoder_repo_id and decoder_model_name_template), (
        "Pass only one of --decoder_repo_id / --decoder_model_name_template."
    )

    tokenizer = get_tokenizer(args.target_model_name)

    # Load base model once
    base_model = get_model(args.target_model_name, tokenizer, device="cuda:0")
    base_model.eval()

    # Determine layers
    if "gemma" in args.target_model_name:
        num_hidden = base_model.config.text_config.num_hidden_layers
    else:
        num_hidden = base_model.config.num_hidden_layers
    max_layer = args.max_layer_to_read if args.max_layer_to_read > 0 else num_hidden
    layers = list(range(args.min_layer_to_read, max_layer))
    print(f"Evaluating layers {layers[0]}–{layers[-1]} ({len(layers)} total)")

    # Resolve each layer to a (model_id, subfolder) pair. For a Hub repo the
    # layer index selects a subfolder; for the local template it is baked into
    # the path and there is no subfolder. load_peft_weights and
    # PeftModel.from_pretrained both accept either form, so the rest of the
    # pipeline is unchanged.
    if decoder_repo_id:
        subfolder_template = args.decoder_subfolder_template or "read{layer}"
        adapter_refs = {
            layer: (decoder_repo_id, subfolder_template.format(layer=layer))
            for layer in layers
        }
        print(f"Resolving {len(layers)} adapters from Hub repo {decoder_repo_id}")
    else:
        adapter_refs = {
            layer: (decoder_model_name_template.format(layer=layer), None)
            for layer in layers
        }
        for layer, (path, _) in adapter_refs.items():
            assert os.path.isdir(path), f"Adapter not found for layer {layer}: {path}"

    def _hub_kwargs(subfolder):
        return {"subfolder": subfolder} if subfolder else {}

    # Preload all adapter state dicts to CPU RAM once (avoids repeated disk reads,
    # and for a Hub repo downloads each layer exactly once into the HF cache).
    # Keys are in the saved format (no adapter name); set_peft_model_state_dict
    # inserts "active" at load time.
    print(f"Preloading {len(layers)} adapter state dicts to CPU RAM...")
    adapter_state_dicts = {
        layer: load_peft_weights(model_id, device="cpu", **_hub_kwargs(subfolder))
        for layer, (model_id, subfolder) in adapter_refs.items()
    }
    print(f"Preloaded ~{sum(sum(v.nbytes for v in sd.values()) for sd in adapter_state_dicts.values()) / 1e9:.1f} GB to CPU RAM")

    # Wrap as PeftModel using the first layer's adapter to get the PEFT structure.
    # Subsequent layers just overwrite the "active" weights via set_peft_model_state_dict.
    first_model_id, first_subfolder = adapter_refs[layers[0]]
    model = PeftModel.from_pretrained(
        base_model,
        first_model_id,
        adapter_name="active",
        **_hub_kwargs(first_subfolder),
    )
    model.eval()

    # Precompute stable module references (survive adapter swaps)
    module_read_all, module_write_all = get_modules(
        model,
        model,
        min_layer_to_read=args.min_layer_to_read,
        max_layer_to_read=max_layer,
        num_layers_to_read=args.num_layers_to_read,
        layer_to_write=args.layer_to_write,
        module_setup=args.module_setup,
    )
    # In "read-vary_write-fixed_n-fixed" mode module_write is the same for
    # every read layer, so we only need the first entry.
    module_write = module_write_all[0]

    chat_template = ENCODER_CHAT_TEMPLATES.get(tokenizer.name_or_path, None)

    if args.dataset == "blend":
        total = load_blend(args.data_dir)
    elif args.dataset == "candle":
        total = load_candle(args.data_dir)
    elif args.dataset == "candle_qa":
        # same items as candle_cloze, phrased as wh-questions
        total = load_candle_pilot(args.data_dir, "qa", args.candle_qa_file)
    elif args.dataset == "candle_cloze":
        # same items as candle_qa, phrased as [blank] cloze (control)
        total = load_candle_pilot(args.data_dir, "cloze", args.candle_qa_file)
    elif args.dataset == "mmlu":
        total = load_mmlu()
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    model_prefix = MODEL_PREFIX.get(
        args.target_model_name,
        args.target_model_name.split("/")[-1].replace("-", "_"),
    )
    output_path = f"./{args.dataset}_scope/{model_prefix}_{args.seed}"

    sorted_country = sorted(total)[args.start_num : args.start_num + num_countries]
    print(f"Countries this run: {sorted_country}")

    for country in sorted_country:
        country_questions = total[country]
        print(f"Processing {country}...")

        output_file = f"{args.file_prefix}_result_{country}_layers{args.min_layer_to_read}-{max_layer - 1}.csv"
        if os.path.exists(os.path.join(output_path, output_file)):
            print(f"{output_file} already exists, skipping")
            continue

        decoded_results = inspect_entities(
            args,
            country_questions,
            model,
            tokenizer,
            module_read_all,
            module_write,
            adapter_state_dicts,
            layers,
            chat_template,
        )
        os.makedirs(output_path, exist_ok=True)
        decoded_results.to_csv(os.path.join(output_path, output_file), index=False)
        print(f"Saved {os.path.join(output_path, output_file)}")


if __name__ == "__main__":
    fire.Fire(main)
