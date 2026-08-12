#!/usr/bin/env bash
# Fetch the third-party corpora Cultrace evaluates on.
#
# None of these are redistributed in this repository -- they belong to their
# original authors and carry their own licenses (see the README "Data" section).
# This script pulls them into $DATA_DIR (default: data/external/).
#
# Usage:
#   ./scripts/data/download_data.sh              # everything that can be automated
#   ./scripts/data/download_data.sh patchscopes  # just one target
#   DATA_DIR=/scratch/corpora ./scripts/data/download_data.sh
#
# Targets: patchscopes | blend | candle | all (default)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

TARGET="${1:-all}"
mkdir -p "$DATA_DIR"
echo "DATA_DIR=$DATA_DIR"

# --- Patchscopes factual relations -----------------------------------------
# Used by cultrace.feature_extraction (scripts/eval/extract_lit.sh) to
# reproduce the factual-recall probe.
#
# NOTE: the original Patchscopes repo (PAIR-code/patchscopes) is no longer
# reachable on GitHub. The mirror below is the surviving copy of the same
# preprocessed TSVs, Apache-2.0. If it disappears too, regenerate the files
# with the Patchscopes preprocessing code or contact the authors.
download_patchscopes() {
    local dir="${PATCHSCOPES_DIR:-$DATA_DIR/patchscopes_factual}"
    local base="https://raw.githubusercontent.com/cywinski/patchscopes/main/patchscopes/code/preprocessed_data/factual"
    local relations=(
        country_currency
        food_from_country
        person_plays_position_in_sport
        person_plays_pro_sport
        product_by_company
        star_constellation
    )
    mkdir -p "$dir"
    for rel in "${relations[@]}"; do
        if [ -s "$dir/$rel.tsv" ]; then
            echo "  [skip] $rel.tsv"
        else
            echo "  [get ] $rel.tsv"
            curl -fsSL "$base/$rel.tsv" -o "$dir/$rel.tsv"
        fi
    done
    echo "Patchscopes factual data -> $dir"
}

# --- BLEnD -------------------------------------------------------------------
# Everyday-knowledge QA across 16 regions; the primary Cultrace dataset
# (--dataset blend). cultrace.multiscope expects $DATA_DIR/BLEnD/data/.
#
# NOTE: the BLEnD repository ships no LICENSE file. Check with its authors
# before redistributing any of it; we only ever read it locally.
download_blend() {
    local dir="$DATA_DIR/BLEnD"
    if [ -d "$dir/.git" ]; then
        echo "  [skip] BLEnD already cloned"
    else
        git clone --depth 1 https://github.com/nlee0212/BLEnD.git "$dir"
    fi
    echo "BLEnD -> $dir"
}

# --- CANDLE ------------------------------------------------------------------
# Cultural commonsense assertions (Nguyen et al., WWW 2023), CC-BY-4.0.
# We pull the copy mirrored in copenlu/cultural-name-bias, which is the same
# knowledge base in the CSV layout the CulTrace loaders expect.
#
# NOTE: this is the RAW knowledge base -- 34,803 assertions over 195 subjects,
# with columns:
#     domain, subject, facet, concepts, assertion, raw_sentences
#
# The file the loaders actually read, candle_kg_0608.csv, is a *derived* file
# with three extra columns (concept, decision, explanation) and filtered down
# to the 10 countries used in the paper (1,967 rows). See the note printed
# below for how to get from one to the other.
download_candle() {
    local url="https://raw.githubusercontent.com/copenlu/cultural-name-bias/main/data/candle_kg.csv"
    local raw="$DATA_DIR/candle_kg.csv"

    if [ -s "$raw" ]; then
        echo "  [skip] candle_kg.csv present"
    else
        echo "  [get ] candle_kg.csv (~98 MB)"
        curl -fL --progress-bar "$url" -o "$raw"
    fi

    if [ -s "$DATA_DIR/candle_kg_0608.csv" ]; then
        echo "  [skip] candle_kg_0608.csv present"
        return
    fi

    cat <<EOF

  NOTE: $DATA_DIR/candle_kg.csv is the raw CANDLE knowledge base.
  The loaders read candle_kg_0608.csv, which is derived from it in two steps:

    1. Concept annotation. 34% of assertions list more than one concept, and
       the cloze builder needs to know WHICH one to blank out. The extra
       columns (concept, decision, explanation) come from the LLM-judge pass
       in bias-candle-assertion-based.py:
         https://github.com/copenlu/cultural-name-bias

    2. Subsampling to the paper's 10 countries, <=40 items per facet:
         python data/sample_candle.py

  You only need this to regenerate the QA set from scratch --
  data/candle_qa_full.json is already in this repo.

EOF
}

case "$TARGET" in
    patchscopes) download_patchscopes ;;
    blend)       download_blend ;;
    candle)      download_candle ;;
    all)         download_patchscopes; download_blend; download_candle ;;
    *)           echo "unknown target: $TARGET (want: patchscopes|blend|candle|all)" >&2; exit 1 ;;
esac
