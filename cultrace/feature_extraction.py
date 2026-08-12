"""Feature-extraction eval from the LatentQA paper (Sec 5.1, Table 1).

Evaluates a LIT decoder on the Patchscopes factual-relation data: the target
model reads a WikiText sentence containing a subject (e.g. "... released in
the United States ..."), we read its activations at min_layer_to_read, and the
decoder is asked the relation question, e.g. INTERPRET([Act], "What is the
currency of the country?"). A generation (max 20 tokens) is correct if it
contains the gold object (case-insensitive substring).

Data: https://github.com/cywinski/patchscopes preprocessed_data/factual TSVs,
fetched by `scripts/data/download_data.sh patchscopes`.

Decoders resolve from the Hub -- nothing has to be downloaded by hand.
--decoder_repo_id points at a layer-sharded repo and --min_layer_to_read
picks the `read{layer}` subfolder:

    python -m cultrace.feature_extraction \
        --decoder_repo_id <owner>/CulTrace-latentqa-decoder-llama-3-8b-instruct \
        --min_layer_to_read 15 --max_layer_to_read 16 \
        --samples 200

--decoder_owner <hf-user> derives the repo from --target_model_name.
--decoder_model_name still takes a single adapter (Hub id or local dir).

Run via scripts/eval/extract_cultrace.sh.
"""

import os
import random

import fire
import numpy as np
import pandas as pd
import torch

from lit.configs.interpret_config import interpret_config
from lit.utils.dataset_utils import (
    lqa_tokenize,
    BASE_DIALOG,
    ENCODER_CHAT_TEMPLATES,
)
from lit.utils.activation_utils import latent_qa
from lit.utils.infra_utils import (
    update_config,
    get_model,
    get_tokenizer,
    get_modules,
)
from cultrace.hub_utils import resolve_decoder, describe

# The 6 relations evaluated in the LatentQA paper (Table 1). The paper gives
# the country_currency question verbatim; the others follow the same pattern
# based on the relation names from Hernandez et al. (2024).
RELATIONS = {
    "country_currency": "What is the currency of the country?",
    "food_from_country": "Which country is the food from?",
    "person_plays_position_in_sport": "What position does the person play in sports?",
    "person_plays_pro_sport": "Which sport does the person play professionally?",
    "product_by_company": "Which company makes the product?",
    "star_constellation": "Which constellation is the star a part of?",
}


def generate_answers(target_model, decoder_model, tokenizer, sources, question, args):
    """Read activations for each source text and ask the decoder `question`."""
    module_read, module_write = get_modules(target_model, decoder_model, **vars(args))
    chat_template = ENCODER_CHAT_TEMPLATES.get(tokenizer.name_or_path, None)

    completions = []
    for start in range(0, len(sources), args.batch_size):
        chunk = sources[start : start + args.batch_size]
        probe_data = []
        for src in chunk:
            read_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": src}],
                tokenize=False,
                add_generation_prompt=True,
                chat_template=chat_template,
            )
            probe_data.append(
                {
                    "read_prompt": read_prompt,
                    "dialog": BASE_DIALOG + [{"role": "user", "content": question}],
                }
            )
        batch = lqa_tokenize(
            probe_data,
            tokenizer,
            name=args.target_model_name,
            generate=True,
            mask_type=None,
            modify_chat_template=args.modify_chat_template,
            mask_all_but_last=True,
        )
        out = latent_qa(
            batch,
            target_model,
            decoder_model,
            module_read[0],
            module_write[0],
            tokenizer,
            shift_position_ids=False,
            generate=True,
            max_new_tokens=args.max_new_tokens,
            no_grad=True,
        )
        # Write inputs are left-padded to a common length, so the prompt part
        # of every generated sequence has the same number of tokens
        num_tokens = batch["tokenized_write"].input_ids.shape[1]
        for i in range(len(out)):
            completions.append(
                tokenizer.decode(out[i][num_tokens:], skip_special_tokens=True)
            )
    return completions


def main(**kwargs):
    args = interpret_config()
    # Extra args beyond interpret_config. These must be declared here rather
    # than passed straight through: update_config only sets attributes that
    # already exist and warns on anything else.
    #
    # Decoder resolution -- see cultrace/hub_utils.py. decoder_repo_id is a
    # layer-sharded Hub repo (min_layer_to_read picks the subfolder);
    # decoder_owner derives that repo from target_model_name; interpret_config
    # already provides decoder_model_name for a single adapter.
    args.decoder_repo_id = ""
    args.decoder_owner = ""
    args.decoder_subfolder_template = "read{layer}"
    args.data_dir = "data/external/patchscopes_factual"
    args.relations = ",".join(RELATIONS)
    args.samples = 500  # distinct facts per relation; 0 = all facts
    args.contexts_per_fact = 1  # context sentences per fact; 0 = all (up to 5)
    args.max_new_tokens = 20
    args.filter_known = False  # keep only rows patchscopes marked is_correct_baseline
    args.out_dir = "out/feature_extraction"
    args.tag = ""
    update_config(args, **kwargs)

    # Resolve the adapter before loading anything, so a bad reference fails
    # fast instead of after the base model is on the GPU.
    decoder_id, decoder_subfolder = resolve_decoder(
        decoder_model_name=getattr(args, "decoder_model_name", ""),
        decoder_repo_id=getattr(args, "decoder_repo_id", ""),
        decoder_owner=getattr(args, "decoder_owner", ""),
        target_model_name=args.target_model_name,
        layer=args.min_layer_to_read,
        subfolder_template=getattr(args, "decoder_subfolder_template", "read{layer}"),
    )
    print(f"Decoder: {describe(decoder_id, decoder_subfolder)}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = get_tokenizer(args.target_model_name)
    target_model = get_model(args.target_model_name, tokenizer, device="cuda:0")
    decoder_model = get_model(
        args.target_model_name,
        tokenizer,
        load_peft_checkpoint=decoder_id,
        peft_subfolder=decoder_subfolder,
        device="cuda:0",
    )
    target_model.eval()
    decoder_model.eval()

    # fire parses "a,b" as a tuple, while a single value stays a string
    relations = (
        list(args.relations)
        if isinstance(args.relations, (list, tuple))
        else args.relations.split(",")
    )
    all_rows = []
    accuracies = {}
    total_n_correct = 0
    total = 0
    for relation in relations:
        question = RELATIONS[relation]
        df = pd.read_csv(
            os.path.join(args.data_dir, f"{relation}.tsv"), sep="\t", index_col=0
        )
        if args.filter_known:
            df = df[df["is_correct_baseline"]]
        # Each fact (sample_id) appears with up to 5 different context
        # sentences; sample at the fact level so no fact is over-represented
        fact_ids = pd.Series(df["sample_id"].unique())
        if args.samples > 0 and len(fact_ids) > args.samples:
            fact_ids = fact_ids.sample(n=args.samples, random_state=args.seed)
            df = df[df["sample_id"].isin(fact_ids)]
        if args.contexts_per_fact > 0:
            df = df.sample(frac=1, random_state=args.seed)
            df = df.groupby("sample_id").head(args.contexts_per_fact)
        sources = [str(s).strip() for s in df["prompt_source"]]

        completions = generate_answers(
            target_model, decoder_model, tokenizer, sources, question, args
        )

        n_correct = 0
        for (_, row), completion in zip(df.iterrows(), completions):
            correct = str(row["object"]).lower() in completion.lower()
            n_correct += correct
            all_rows.append(
                {
                    "relation": relation,
                    "sample_id": row["sample_id"],
                    "subject": row["subject"],
                    "object": row["object"],
                    "prompt_source": row["prompt_source"],
                    "question": question,
                    "generation": completion,
                    "correct": correct,
                }
            )
        accuracies[relation] = n_correct / len(df)
        total_n_correct += n_correct
        total += len(df)
        print(f"{accuracies[relation]:.1%} ({n_correct}/{len(df)})")

    print(total_n_correct / total, total_n_correct, total)

    # print("=" * 60)
    # print(f"Decoder: {args.decoder_model_name}")
    # print(f"Read layer: {args.min_layer_to_read}, write layer: {args.layer_to_write}")
    # for relation, acc in accuracies.items():
    #     print(f"  {relation}: {acc:.1%}")
    # print(f"Average accuracy: {np.mean(list(accuracies.values())):.1%}")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or f"read{args.min_layer_to_read}_write{args.layer_to_write}"
    out_path = os.path.join(args.out_dir, f"{tag}.csv")
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    print(f"Saved per-sample results to {out_path}")


if __name__ == "__main__":
    fire.Fire(main)
