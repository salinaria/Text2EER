#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -a && source .env && set +a
export LLM_BACKEND=openrouter
export PYTHONUNBUFFERED=1

LOG="../Experiments/openrouter_pipeline.log"
mkdir -p ../Experiments ../Dataset/texts

echo "[$(date)] FAST pipeline — dual API keys + 20-model rotation" | tee "$LOG"
echo "[$(date)] Primary text model: meta-llama/llama-3.2-3b-instruct:free" | tee -a "$LOG"

python3 -u generate_dataset_texts.py --pool-size 1 2>&1 | tee -a "$LOG"

echo "[$(date)] Building splits + test experiments" | tee -a "$LOG"
python3 -c "
from eer import UnifiedDataset
from eer.splits import build_splits, save_splits
save_splits(build_splits(UnifiedDataset.load()))
" 2>&1 | tee -a "$LOG"

python3 -u run_text_to_eerd.py --split test --no-render 2>&1 | tee -a "$LOG"
python3 -u run_evaluation.py --split test 2>&1 | tee -a "$LOG"
echo "[$(date)] DONE" | tee -a "$LOG"
