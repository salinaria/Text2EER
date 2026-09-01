#!/usr/bin/env python3
"""
Xlarge-band decomposition (Step 4): is the collapse text-driven, model-driven, or both?

Uses existing ×326 per_record evals — no new API calls.
Splits xlarge (size ≥ 30) by high-text (core_triple_recall ≥ 0.85) vs not,
and contrasts node / pred-fid / procedural vs large band.

Usage::
    python3 analyze_xlarge_decomposition.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from eer import UnifiedDataset

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "xlarge_decomposition"

SOURCES = {
    "gemini": EVAL / "scale_up" / "google_gemini-3-flash-preview_326" / "per_record.json",
    "qwen": EVAL / "scale_up" / "qwen_qwen3.7-plus_326" / "per_record.json",
    "gpt": EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json",
}

HIGH_TEXT = 0.85


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def band4(size: int) -> str:
    if size < 8:
        return "small"
    if size < 15:
        return "medium"
    if size < 30:
        return "large"
    return "xlarge"


def triple_recall(row: dict) -> Optional[float]:
    m = (row.get("methods") or {}).get("triple_extraction") or {}
    for key in ("core_triple_recall", "triple_recall", "recall"):
        v = m.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    v = dig(m, "core.core_triple_recall")
    return float(v) if isinstance(v, (int, float)) else None


def metric(row: dict, method: str, key: str) -> Optional[float]:
    m = (row.get("methods") or {}).get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    if isinstance(v, (int, float)):
        return float(v)
    if method == "prediction_fidelity":
        v2 = dig((row.get("methods") or {}).get("cycle_consistency") or {}, "cycle_score")
        if isinstance(v2, (int, float)):
            return float(v2)
    return None


def mean(xs: List[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


def summarize(rows: List[dict]) -> Dict[str, Any]:
    def collect(method: str, key: str) -> List[float]:
        return [v for r in rows if (v := metric(r, method, key)) is not None]

    return {
        "n": len(rows),
        "node_f1": mean(collect("decomposed_scoring", "node_f1")),
        "edge_f1": mean(collect("decomposed_scoring", "edge_f1")),
        "pred_fid": mean(collect("prediction_fidelity", "fidelity"))
        or mean(collect("prediction_fidelity", "prediction_fidelity")),
        "procedural": mean(collect("declarative_procedural", "procedural.procedural_accuracy")),
        "triple_recall": mean([v for r in rows if (v := triple_recall(r)) is not None]),
        "high_text_rate": round(
            sum(1 for r in rows if (triple_recall(r) or 0) >= HIGH_TEXT) / len(rows), 4
        )
        if rows
        else None,
    }


def main() -> None:
    ds = UnifiedDataset.load()
    size_by_id = {}
    for r in ds.with_gold():
        try:
            g = r.to_graph()
        except Exception:
            continue
        size_by_id[r.id] = len(g.entities) + len(g.relationships)

    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "high_text_threshold": HIGH_TEXT,
        "band_def": "xlarge = size >= 30",
        "models": {},
        "reading": (
            "If xlarge∩high-text still has low node/pred-fid → model/capacity axis. "
            "If xlarge∩high-text recovers toward large-band means → text-completeness "
            "drives the collapse. Mixed ⇒ both."
        ),
    }

    lines = [
        "# Xlarge-band decomposition",
        "",
        "Offline analysis of ×326 strong-model evals. "
        f"High-text = core_triple_recall ≥ {HIGH_TEXT}.",
        "",
    ]

    for name, path in SOURCES.items():
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        enriched = []
        for row in rows:
            if not isinstance(row, dict) or "id" not in row:
                continue
            rid = row["id"]
            size = size_by_id.get(rid)
            if size is None:
                continue
            b = band4(size)
            tr = triple_recall(row)
            enriched.append(
                {
                    **row,
                    "size": size,
                    "band4": b,
                    "high_text": bool(tr is not None and tr >= HIGH_TEXT),
                }
            )

        xlarge = [r for r in enriched if r["band4"] == "xlarge"]
        large = [r for r in enriched if r["band4"] == "large"]
        x_hi = [r for r in xlarge if r["high_text"]]
        x_lo = [r for r in xlarge if not r["high_text"]]

        block = {
            "n_total": len(enriched),
            "large": summarize(large),
            "xlarge": summarize(xlarge),
            "xlarge_high_text": summarize(x_hi),
            "xlarge_low_text": summarize(x_lo),
            "ids_xlarge": sorted(r["id"] for r in xlarge),
            "ids_xlarge_high_text": sorted(r["id"] for r in x_hi),
        }
        # Deltas
        def d(a, b, key):
            if a.get(key) is None or b.get(key) is None:
                return None
            return round(a[key] - b[key], 4)

        block["delta_xlarge_minus_large"] = {
            k: d(block["xlarge"], block["large"], k)
            for k in ("node_f1", "edge_f1", "pred_fid", "procedural", "triple_recall")
        }
        block["delta_xlarge_hi_minus_large"] = {
            k: d(block["xlarge_high_text"], block["large"], k)
            for k in ("node_f1", "edge_f1", "pred_fid", "procedural", "triple_recall")
        }
        report["models"][name] = block

        lines.extend(
            [
                f"## {name}",
                "",
                f"| Slice | n | node F1 | edge F1 | pred-fid | procedural | triple |",
                f"|-------|--:|--------:|--------:|---------:|-----------:|-------:|",
            ]
        )
        for label, key in (
            ("large", "large"),
            ("xlarge", "xlarge"),
            ("xlarge ∩ high-text", "xlarge_high_text"),
            ("xlarge ∩ low-text", "xlarge_low_text"),
        ):
            s = block[key]
            lines.append(
                f"| {label} | {s['n']} | {s['node_f1']} | {s['edge_f1']} | "
                f"{s['pred_fid']} | {s['procedural']} | {s['triple_recall']} |"
            )
        lines.append("")
        lines.append(
            f"- Δ xlarge−large node = {block['delta_xlarge_minus_large'].get('node_f1')}"
        )
        lines.append(
            f"- Δ (xlarge∩high-text)−large node = "
            f"{block['delta_xlarge_hi_minus_large'].get('node_f1')}"
        )
        lines.append("")

    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))
    print(f"[ok] → {OUT}")


if __name__ == "__main__":
    main()
