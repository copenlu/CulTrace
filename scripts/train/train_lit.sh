#!/usr/bin/env bash
# Train a LIT decoder for a given (read layer, write layer) pair.
#
# Usage:
#   ./train_lit.sh                 # defaults: read layer 15, write layer 0
#   ./train_lit.sh 21 0            # read layer 21, write layer 0
#   ./train_lit.sh 15 5            # read layer 15, write layer 5
#   NUM_GPUS=4 ./train_lit.sh 15 0 # multi-GPU DDP

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

set -euo pipefail

MIN_LAYER_TO_READ="${1:-0}"
LAYER_TO_WRITE="${2:-0}"
# We read exactly one layer, so max = min + 1
MAX_LAYER_TO_READ=$((MIN_LAYER_TO_READ + 1))

MODEL="${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
NUM_GPUS="${NUM_GPUS:-1}"


# Each (read, write) pair gets its own output dir; inside it, every launch
# creates a fresh auto-incremented experiment folder (000, 001, ...) with
# checkpoints saved under <experiment>/checkpoints/.
OUTPUT_DIR="out/runs/llama3-8b_read${MIN_LAYER_TO_READ}_write${LAYER_TO_WRITE}"

"$TORCHRUN" --nnodes 1 --nproc-per-node "$NUM_GPUS" -m lit.train \
    --target_model_name "$MODEL" \
    --train_stimulus_completion data/train/stimulus_completion.json \
    --train_stimulus data/train/stimulus.json \
    --train_control data/train/control.json \
    --train_qa data/train/qa.json \
    --min_layer_to_read "$MIN_LAYER_TO_READ" \
    --max_layer_to_read "$MAX_LAYER_TO_READ" \
    --layer_to_write "$LAYER_TO_WRITE" \
    --gradient_accumulation_steps 16 \
    --output_dir "$OUTPUT_DIR" \
    --save_every_n_steps 10000 \
    --run_name "lit_read${MIN_LAYER_TO_READ}_write${LAYER_TO_WRITE}"
    # Optional extras:
    #   --train_system data/train/system.json   # system-prompt data added in this repo
    #   --use_wandb                              # needs lit/configs/wandb_config.py filled in
    #   --eval_ppl --eval_stimulus_completion data/eval/stimulus_completion.json \
    #     --eval_stimulus data/eval/stimulus.json --eval_control data/eval/control.json \
    #     --eval_qa data/eval/qa.json --eval_every_n_steps 1000
