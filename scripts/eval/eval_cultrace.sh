#!/usr/bin/env bash
# Perplexity of a CulTrace decoder on the LatentQA eval set, layer by layer.
#
# Decoders stream from the Hugging Face Hub -- nothing needs downloading first.
# The released repos hold one adapter per read layer in a `read{L}/` subfolder,
# so a single repo covers the whole sweep.
#
# Usage:
#   ./scripts/eval/eval_cultrace.sh                 # released decoder, layers 0-31
#   ./scripts/eval/eval_cultrace.sh <repo-or-path>  # a specific decoder
#
# The argument may be:
#   - a layer-sharded Hub repo   <owner>/CulTrace-latentqa-decoder-...
#   - a single-adapter Hub id    aypan17/latentqa_llama-3-8b-instruct
#   - a local checkpoint dir     out/runs/.../checkpoints/epoch0-steps8105
# The first is swept per layer; the other two are evaluated as-is at each layer.
#
# Overrides:
#   HF_OWNER=<user>   Hub account holding the released decoders
#   LAYERS="0 15 31"  evaluate only these read layers
#   NUM_GPUS=2
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Hub account holding the released decoders.
HF_OWNER="${HF_OWNER:-copenlu}"

MODEL="${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
# MODEL="mistralai/Ministral-8B-Instruct-2410"
# MODEL="google/gemma-3-4b-it"

# final layer: llama 31 / gemma 33 / ministral 35
LAYERS="${LAYERS:-$(seq 0 31)}"
LAYER_TO_WRITE="${LAYER_TO_WRITE:-0}"
NUM_GPUS="${NUM_GPUS:-1}"

# With no argument, let the module derive the released repo from the target
# model (see DECODER_REPOS in cultrace/hub_utils.py). With one, decide whether
# it is a layer-sharded repo or a single fixed adapter.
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
    "$TORCHRUN" --nnodes 1 --nproc-per-node "$NUM_GPUS" -m cultrace.eval \
        "${DECODER_ARGS[@]}" \
        --target_model_name "$MODEL" \
        --eval_ppl \
        --eval_stimulus_completion data/eval/stimulus_completion.json \
        --eval_stimulus data/eval/stimulus.json \
        --eval_control data/eval/control.json \
        --eval_qa data/eval/qa.json \
        --min_layer_to_read "$LAYER" \
        --max_layer_to_read "$((LAYER + 1))" \
        --layer_to_write "$LAYER_TO_WRITE"
done
