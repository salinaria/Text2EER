#!/usr/bin/env python3
"""Merge parallel lay48 shard stacks back into the primary stack directory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_f_q2_stack_pilot import _write_summary  # noqa: E402

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
IDS_FILE = Path(__file__).resolve().parent / "lay48_fev_ids.txt"

METRICS = [
    "node_f1",
    "edge_f1",
    "procedural",
    "soft_fact_f1",
    "soft_precision",
    "soft_recall",
    "exact_fact_f1",
]

CONFIG = {
    "llama": {
        "main": "stack_f_q2_goldfree_lay48_none_llama31_meta-llama_llama-3.1-8b-instruct",
        "shards": [
            "stack_f_q2_goldfree_lay48_none_llama31_s0_meta-llama_llama-3.1-8b-instruct",
            "stack_f_q2_goldfree_lay48_none_llama31_s1_meta-llama_llama-3.1-8b-instruct",
        ],
        "model": "meta-llama/llama-3.1-8b-instruct",
        "tag": "stack_f_q2_goldfree_lay48_none_llama31",
    },
    "gemma": {
        "main": "stack_f_q2_goldfree_lay48_none_gemma3_google_gemma-3-27b-it",
        "shards": [
            "stack_f_q2_goldfree_lay48_none_gemma3_s0_google_gemma-3-27b-it",
            "stack_f_q2_goldfree_lay48_none_gemma3_s1_google_gemma-3-27b-it",
        ],
        "model": "google/gemma-3-27b-it",
        "tag": "stack_f_q2_goldfree_lay48_none_gemma3",
    },
}


def _load_rows(path: Path) -> list:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def merge_one(name: str) -> None:
    cfg = CONFIG[name]
    main = PILOT / cfg["main"]
    main.mkdir(parents=True, exist_ok=True)
    by_id: dict = {}
    for row in _load_rows(main / "per_cell.json"):
        by_id[row["id"]] = row
    added = 0
    for shard_name in cfg["shards"]:
        shard = PILOT / shard_name
        for row in _load_rows(shard / "per_cell.json"):
            if row.get("ok") and row["id"] not in by_id:
                by_id[row["id"]] = row
                added += 1
    ids = [
        ln.strip()
        for ln in IDS_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    per_cell = [by_id[i] for i in ids if i in by_id]
    sources = sorted({r.get("source", "") for r in per_cell if r.get("source")})
    main_pc = main / "per_cell.json"
    main_pc.write_text(json.dumps(per_cell, indent=2, ensure_ascii=False), encoding="utf-8")

    class Args:
        model = cfg["model"]
        tag = cfg["tag"]
        guard = False
        reextract = True
        text_variant = "human"
        seed = 42
        gold_free_checker = True

    _write_summary(main, per_cell, ids, Args(), sources, METRICS)
    n_ok = sum(1 for r in per_cell if r.get("ok"))
    print(f"[merge] {name}: +{added} new cells, total {n_ok}/48 -> {main / 'summary.json'}")


def main() -> None:
    for name in sys.argv[1:] or CONFIG:
        merge_one(name)


if __name__ == "__main__":
    main()
