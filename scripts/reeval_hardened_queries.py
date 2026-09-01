#!/usr/bin/env python3
"""
Re-score hardened downstream queries on existing pipelines (local, no LLM).

Usage::
    python3 reeval_hardened_queries.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.eval_methods.downstream_queries import score_downstream_queries

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
PIPE = RESEARCH / "Experiments" / "text-to-eerd"
OUT = EVAL / "mining" / "hardened_queries.json"

CONDITIONS = {
    "free": PIPE / "openai_gpt-oss-20b-free" / "all_ready",
    "llama_8b": PIPE / "meta-llama_llama-3.1-8b-instruct" / "all_ready",
    "gemini": PIPE / "google_gemini-3-flash-preview" / "pilot_49",
    "qwen": PIPE / "qwen_qwen3.7-plus" / "pilot_49",
}


def mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    result: Dict[str, Any] = {"note": "Hardened queries: 2-hop + PK-strict primary rate"}
    for label, pdir in CONDITIONS.items():
        if not pdir.exists():
            continue
        rates_strict, rates_loose, rates_2hop = [], [], []
        n = 0
        for pipe in pdir.glob("*/pipeline.json"):
            rid = pipe.parent.name
            rec = by_id.get(rid)
            if not rec:
                continue
            try:
                data = json.loads(pipe.read_text())
                pred = from_dict(data["canonical"])
                gold = rec.to_graph()
            except Exception:
                continue
            sc = score_downstream_queries(pred, gold, include_two_hop=True, require_pk=True)
            rates_strict.append(sc.get("query_support_rate_strict", sc.get("query_support_rate")))
            rates_loose.append(sc.get("query_support_rate_loose", sc.get("query_support_rate")))
            rates_2hop.append(sc.get("query_support_rate_2hop_strict", 0.0))
            n += 1
        result[label] = {
            "n": n,
            "mean_strict": mean(rates_strict),
            "mean_loose": mean(rates_loose),
            "mean_2hop_strict": mean(rates_2hop),
        }
        print(label, result[label])
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ok] → {OUT}")


if __name__ == "__main__":
    main()
