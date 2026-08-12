#!/usr/bin/env bash
# Feature-extraction eval (LatentQA paper Sec 5.1 / Table 1) on the
# Patchscopes factual-relation data, layer by layer.
#
# Decoders stream from the Hugging Face Hub -- nothing needs downloading first.
# The released repos hold one adapter per read layer in a `read{L}/` subfolder.
#
# Usage:
#   ./scripts/eval/extract_cultrace.sh                 # released decoder
#   ./scripts/eval/extract_cultrace.sh <repo-or-path>  # a specific decoder
#
# The argument may be a layer-sharded Hub repo, a single-adapter Hub id, or a
# local checkpoint dir -- same rules as eval_cultrace.sh.
#
# Overrides:
#   HF_OWNER=<user>       Hub account holding the released decoders
#   LAYERS="6 15 33"      evaluate only these read layers
#   EXTRA_ARGS="--samples 0 --contexts_per_fact 0"
#
# Useful EXTRA_ARGS:
#   --samples 0             all facts instead of 500 per relation
#   --contexts_per_fact 0   all (up to 5) context sentences per fact
#   --filter_known          only facts patchscopes marked is_correct_baseline
#   --relations country_currency,star_constellation
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Hub account holding the released decoders.
HF_OWNER="${HF_OWNER:-copenlu}"

MODEL="${MODEL:-google/gemma-3-4b-it}"
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# MODEL="mistralai/Ministral-8B-Instruct-2410"

# final layer: llama 31 / gemma 33 / ministral 35
LAYERS="${LAYERS:-$(seq 6 33)}"
LAYER_TO_WRITE="${LAYER_TO_WRITE:-0}"
PATCHSCOPES_DATA="${PATCHSCOPES_DIR:-$DATA_DIR/patchscopes_factual}"

if [ ! -s "$PATCHSCOPES_DATA/country_currency.tsv" ]; then
    echo "Patchscopes factual data not found in $PATCHSCOPES_DATA" >&2
    echo "Run: ./scripts/data/download_data.sh patchscopes" >&2
    exit 1
fi

DECODER="${1:-}"
if [ -z "$DECODER" ]; then
    DECODER_ARGS=(--decoder_owner "$HF_OWNER")
elif [[ "$DECODER" == *CulTrace-latentqa-decoder-* ]]; then
    DECODER_ARGS=(--decoder_repo_id "$DECODER")
else
    DECODER_ARGS=(--decoder_model_name "$DECODER")
fi

for LAYER in $LAYERS; do
    echo "===== read layer $LAYER (max $((LAYER + 1))), write layer $LAYER_TO_WRITE ====="
    "$PYTHON" -m cultrace.feature_extraction \
        "${DECODER_ARGS[@]}" \
        --target_model_name "$MODEL" \
        --data_dir "$PATCHSCOPES_DATA" \
        --min_layer_to_read "$LAYER" \
        --max_layer_to_read "$((LAYER + 1))" \
        --layer_to_write "$LAYER_TO_WRITE" \
        ${EXTRA_ARGS:-}
done
