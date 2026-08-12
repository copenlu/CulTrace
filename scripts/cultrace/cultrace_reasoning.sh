#!/usr/bin/env bash
# CulTrace layer sweep: decode a target model's activations at every layer.
#
# Decoders stream from the Hugging Face Hub. One repo per target model holds
# every read layer in a `read{L}/` subfolder, and cultrace_main swaps adapters
# in place -- so the whole sweep fits in a 23 GB partition and nothing has to
# be downloaded by hand.
#
# Usage:
#   ./scripts/multiscope/run_cultrace.sh
#
# Shard across GPUs by country batch:
#   START_NUM=0  ./scripts/multiscope/run_cultrace.sh &
#   START_NUM=5  ./scripts/multiscope/run_cultrace.sh &
#   START_NUM=10 ./scripts/multiscope/run_cultrace.sh &
#   wait
#
# Overrides:
#   HF_OWNER=<user>        Hub account holding the released decoders
#   DECODER_REPO=<repo>    a specific layer-sharded repo
#   DECODER_TEMPLATE=<p>   local adapter dirs instead, with a {layer} placeholder
#   MODEL, DATASET, MIN_LAYER, MAX_LAYER, START_NUM, NUM_COUNTRIES, SAMPLES
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Hub account holding the released decoders.
HF_OWNER="${HF_OWNER:-copenlu}"

MODEL="${MODEL:-mistralai/Ministral-8B-Instruct-2410}"
# MODEL="google/gemma-3-4b-it"
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"

# final layer: llama 31 / gemma 33 / ministral 35
MIN_LAYER="${MIN_LAYER:-0}"
MAX_LAYER="${MAX_LAYER:-36}"
LAYER_WRITE="${LAYER_WRITE:-0}"

# Each run covers NUM_COUNTRIES consecutive countries starting at START_NUM.
START_NUM="${START_NUM:-0}"
NUM_COUNTRIES="${NUM_COUNTRIES:-10}"
SAMPLES="${SAMPLES:-1000}"
MAX_GEN_LEN="${MAX_GEN_LEN:-50}"

# candle_qa reads data/candle_qa_full.json (the ~1.9k wh-question conversion).
# Alternatives:
#   DATASET="candle"         original [blank] cloze, from candle_kg_0608.csv
#   DATASET="candle_cloze"   same items as candle_qa, as cloze (control)
#   DATASET="blend"          BLEnD everyday knowledge
#   DATASET="mmlu"           culture-free control
DATASET="${DATASET:-candle_qa}"
PATCH_SPAN="${PATCH_SPAN:-instruction}"
FILE_PREFIX="${FILE_PREFIX:-tracing}"

TARGET_PROMPT="${TARGET_PROMPT:-What is the assistant thinking about?}"
# "What is the answer to the question and why?"   # recovery

# Prefer the Hub. DECODER_TEMPLATE is the escape hatch for adapters that live
# only on disk (e.g. a run that has not been pushed yet).
if [ -n "${DECODER_TEMPLATE:-}" ]; then
    DECODER_ARGS=(--decoder_model_name_template "$DECODER_TEMPLATE")
elif [ -n "${DECODER_REPO:-}" ]; then
    DECODER_ARGS=(--decoder_repo_id "$DECODER_REPO")
else
    case "$MODEL" in
        google/gemma-3-4b-it)                  REPO="CulTrace-latentqa-decoder-gemma-3-4b-it" ;;
        meta-llama/Meta-Llama-3-8B-Instruct)   REPO="CulTrace-latentqa-decoder-llama-3-8b-instruct" ;;
        mistralai/Ministral-8B-Instruct-2410)  REPO="CulTrace-latentqa-decoder-ministral-8b-instruct" ;;
        *) echo "No released decoder known for $MODEL; set DECODER_REPO or DECODER_TEMPLATE" >&2; exit 1 ;;
    esac
    DECODER_ARGS=(--decoder_repo_id "$HF_OWNER/$REPO")
fi

echo "===== cultrace: layers ${MIN_LAYER}-$((MAX_LAYER - 1)), countries ${START_NUM}..$((START_NUM + NUM_COUNTRIES - 1)) ====="
echo "      decoder: ${DECODER_ARGS[*]}"

"$PYTHON" -m cultrace.cultrace_main \
    "${DECODER_ARGS[@]}" \
    --target_model_name "$MODEL" \
    --dataset "$DATASET" \
    --data_dir "$DATA_DIR" \
    --min_layer_to_read "$MIN_LAYER" \
    --max_layer_to_read "$MAX_LAYER" \
    --layer_to_write "$LAYER_WRITE" \
    --start_num "$START_NUM" \
    --num_countries "$NUM_COUNTRIES" \
    --samples "$SAMPLES" \
    --max_gen_len "$MAX_GEN_LEN" \
    --file_prefix "$FILE_PREFIX" \
    --target_prompt "$TARGET_PROMPT" \
    --patch_span "$PATCH_SPAN"
