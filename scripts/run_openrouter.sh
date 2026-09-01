#!/usr/bin/env bash
# Full OpenRouter pipeline: LLM+RAG text generation → rebuild index → experiments → eval
#
# Prerequisites:
#   export OPENROUTER_API_KEY=your-key   OR put it in scripts/.env
#
# Usage:
#   ./run_openrouter.sh                    # full pipeline (background)
#   ./run_openrouter.sh smoke              # 3 graphs + 3 test records
#   ./run_openrouter.sh generate           # text pools only
#   ./run_openrouter.sh experiment test    # experiments on test split
set -euo pipefail

cd "$(dirname "$0")"
export LLM_BACKEND=openrouter

# Load scripts/.env if present
if [ -f .env ]; then
  set -a; source .env; set +a
fi

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "[ERROR] Set OPENROUTER_API_KEY in scripts/.env or environment"
  exit 1
fi

MODE="${1:-all}"
SPLIT="${2:-test}"
LIMIT="${3:-0}"

LIMIT_ARG=""
if [ "$LIMIT" != "0" ]; then
  LIMIT_ARG="--limit $LIMIT"
fi

TEXT_MODEL="${OPENROUTER_TEXT_MODEL:-google/gemma-4-31b-it:free}"
EXTRACT_MODEL="${OPENROUTER_EXTRACTOR_MODEL:-openai/gpt-oss-120b:free}"

LOG="../Experiments/openrouter_${MODE}.log"
mkdir -p ../Experiments

echo "[*] OpenRouter pipeline — mode=$MODE"
echo "[*] Text model:      $TEXT_MODEL"
echo "[*] Extractor model: $EXTRACT_MODEL"
echo "[*] Log: $LOG"

_run_generate() {
  python3 generate_dataset_texts.py \
    --pool-size 3 \
    --model "$TEXT_MODEL" \
    $LIMIT_ARG "$@"
}

_run_build() {
  python3 build_unified_dataset.py --pool-size 3
}

_run_experiment() {
  python3 run_text_to_eerd.py \
    --split "$SPLIT" \
    --model "$EXTRACT_MODEL" \
    --no-render \
    $LIMIT_ARG
}

_run_eval() {
  python3 run_evaluation.py \
    --split "$SPLIT" \
    --model "$EXTRACT_MODEL" \
    $LIMIT_ARG
}

case "$MODE" in
  smoke)
    _run_generate
    _run_build
    _run_experiment
    _run_eval
    ;;
  generate)
    _run_generate
    _run_build
    ;;
  experiment)
    _run_experiment
    _run_eval
    ;;
  all)
    _run_generate
    _run_build
    _run_experiment
    _run_eval
    ;;
  *)
    echo "Usage: $0 [smoke|generate|experiment|all] [split] [limit]"
    exit 1
    ;;
esac

echo "[*] Done — see $LOG and ../Experiments/"
