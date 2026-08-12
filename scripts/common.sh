# Shared defaults for CulTrace scripts. Sourced, not executed.
#
# Override any of these from the environment, e.g.
#   PYTHON=/path/to/venv/bin/python DATA_DIR=/scratch/corpora ./scripts/train/train_lit.sh
#
# Nothing here is machine-specific: by default everything resolves against
# whatever python/torchrun are on PATH, and against ./data/external.

# --- interpreters -----------------------------------------------------------
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
# Separate interpreter for the vLLM-based data conversion (scripts/data/),
# which usually lives in its own environment.
VLLM_PYTHON="${VLLM_PYTHON:-$PYTHON}"
export PYTHON TORCHRUN VLLM_PYTHON

# --- paths ------------------------------------------------------------------
# Repo root, regardless of where the script was invoked from.
_cultrace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Where the external corpora live (BLEnD/, candle_kg.csv, patchscopes_factual/).
# See scripts/data/download_data.sh and the "Data" section of the README.
DATA_DIR="${DATA_DIR:-$_cultrace_root/data/external}"
export DATA_DIR

# Scripts invoke modules as `python -m cultrace.X` and refer to repo files by
# relative path, so run from the repo root regardless of caller cwd.
cd "$_cultrace_root"

# --- Hugging Face -----------------------------------------------------------
# Read by huggingface_hub inside the Python process. Gated models (Llama-3,
# Gemma-3) and the decoder repos need it. Uses the token written by
# `huggingface-cli login` unless HF_TOKEN or HF_TOKEN_FILE is set explicitly.
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}" 2>/dev/null)}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
