#!/usr/bin/env python3
"""Small Claude Direct batch on generated technical texts (books+internet+benchmark)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from run_scale_sequence import phase_eval, phase_extract

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"
os.environ["OPENROUTER_PIN_MODEL"] = "1"

MODEL = "anthropic/claude-sonnet-4.5"
SUBDIR = "generated_direct16"
LABEL = "anthropic_claude-sonnet-4.5_generated16"

# Established books+internet pilot IDs plus four medium production schemas.
IDS = [
    "internet-2",
    "internet-12",
    "internet-14",
    "internet-27",
    "internet-33",
    "internet-37",
    "internet-38",
    "internet-41",
    "books-elmasri_14",
    "books-elmasri_16",
    "books-elmasri_17",
    "books-elmasri_18",
    "benchmark-employees",
    "benchmark-spider_activity_1",
    "benchmark-spider_car_1",
    "benchmark-classicmodels",
]


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    records = []
    for rid in IDS:
        if rid not in by_id:
            raise SystemExit(f"missing id {rid}")
        records.append(by_id[rid])

    print(f"[claude-gen16] extract n={len(records)} model={MODEL}", flush=True)
    phase_extract(records, MODEL, SUBDIR, skip_existing=True, limit=0, order="small-first")

    from run_scale_sequence import PIPE_ROOT, model_slug

    pipe_dir = PIPE_ROOT / model_slug(MODEL) / SUBDIR
    print(f"[claude-gen16] eval {pipe_dir}", flush=True)
    summary = phase_eval(records, pipe_dir, LABEL)
    means = (summary.get("means") or summary.get("aggregate") or {})
    print(json.dumps({"n": summary.get("n_evaluated"), "means_keys": list(means)[:20]}, indent=2))


if __name__ == "__main__":
    main()
