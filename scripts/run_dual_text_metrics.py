#!/usr/bin/env python3
"""
Dual-channel text metrics (literal + soft triple recall, Gricean, channel, style).

Usage::
    python3 run_dual_text_metrics.py
    python3 run_dual_text_metrics.py --sources books,internet --limit 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from eer import UnifiedDataset
from eer.channel import measure_channel
from eer.eval_methods.gricean import score_gricean
from eer.eval_methods.nli_text_quality import score_nli_text_quality
from eer.eval_methods.triple_extraction import score_triple_extraction
from eer.style_verify import score_style
from eer.text_layout import source_from_id

RESEARCH = Path(__file__).resolve().parents[1]
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "dual_channel_text_metrics_v2"

DEFAULT_SOURCES = ("books", "internet", "benchmark", "generated_hard")


def _mean(xs: List[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


def score_channel(graph, text: str) -> Dict[str, Any]:
    """Score one text against gold with literal+soft triples."""
    lit = score_triple_extraction(graph, text, mode="literal")
    soft = score_triple_extraction(graph, text, mode="soft")
    nli = score_nli_text_quality(graph, text, use_nli=False)
    gr = score_gricean(graph, text)
    ch = measure_channel(text, graph, use_nli=False)
    chd = ch.to_dict()
    chd["noise_level"] = ch.noise_level
    chd.pop("fact_details", None)
    return {
        "n_words": len(text.split()),
        "core_triple_recall_literal": lit.get("core_triple_recall"),
        "core_triple_recall_soft": soft.get("core_triple_recall_soft"),
        "nli_coverage": nli.get("coverage"),
        "under_description": gr.get("under_description"),
        "over_description": gr.get("over_description"),
        "quantity_score": gr.get("quantity_score"),
        "explicitness_rate": chd.get("explicitness_rate"),
        "lexical_distance": chd.get("lexical_distance"),
        "discourse_scatter": chd.get("discourse_scatter"),
        "noise_level": chd.get("noise_level"),
        "style": score_style(text).to_dict(),
    }


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "n_words",
        "core_triple_recall_literal",
        "core_triple_recall_soft",
        "nli_coverage",
        "under_description",
        "quantity_score",
        "explicitness_rate",
        "lexical_distance",
        "noise_level",
    ]
    out: Dict[str, Any] = {"n": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = {"mean": _mean(vals), "n": len(vals)}
    # soft parity gap (human - tech) when both present on paired rows handled outside
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    want = {s.strip() for s in args.sources.split(",") if s.strip()}

    ds = UnifiedDataset.load()
    recs = []
    for r in ds.records:
        src = r.source if r.source in want else source_from_id(r.id)
        if src in want:
            recs.append((src, r))
    recs.sort(key=lambda x: x[1].id)
    if args.limit:
        recs = recs[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[*] dual metrics v2 n={len(recs)} → {OUT_DIR}", flush=True)

    by_src: Dict[str, Dict[str, List[dict]]] = {}
    paired_gaps: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, (src, rec) in enumerate(recs, 1):
        tech = rec.load_text(variant="technical") or ""
        human = rec.load_text(variant="human") or ""
        if not tech.strip() or not human.strip():
            print(f"[{i}/{len(recs)}] SKIP {rec.id}", flush=True)
            continue
        try:
            gold = rec.to_graph()
        except Exception as exc:
            print(f"[{i}/{len(recs)}] FAIL {rec.id} {exc}", flush=True)
            continue

        print(f"[{i}/{len(recs)}] {rec.id}", flush=True)
        tr = score_channel(gold, tech)
        hr = score_channel(gold, human)
        by_src.setdefault(src, {"technical": [], "human": []})
        by_src[src]["technical"].append({"id": rec.id, **tr})
        by_src[src]["human"].append({"id": rec.id, **hr})
        paired_gaps.append(
            {
                "id": rec.id,
                "source": src,
                "delta_soft": round(
                    (hr["core_triple_recall_soft"] or 0)
                    - (tr["core_triple_recall_soft"] or 0),
                    4,
                ),
                "delta_literal": round(
                    (hr["core_triple_recall_literal"] or 0)
                    - (tr["core_triple_recall_literal"] or 0),
                    4,
                ),
                "delta_noise": round(
                    (hr["noise_level"] or 0) - (tr["noise_level"] or 0), 4
                ),
                "tech_soft": tr["core_triple_recall_soft"],
                "human_soft": hr["core_triple_recall_soft"],
                "tech_lit": tr["core_triple_recall_literal"],
                "human_lit": hr["core_triple_recall_literal"],
            }
        )

    summary: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 1),
        "sources": {},
        "overall": {},
    }
    all_tech: List[dict] = []
    all_human: List[dict] = []
    for src, blob in by_src.items():
        summary["sources"][src] = {
            "technical": aggregate(blob["technical"]),
            "human": aggregate(blob["human"]),
        }
        all_tech.extend(blob["technical"])
        all_human.extend(blob["human"])
        (OUT_DIR / f"per_record_{src}_technical.json").write_text(
            json.dumps(blob["technical"], indent=2), encoding="utf-8"
        )
        (OUT_DIR / f"per_record_{src}_human.json").write_text(
            json.dumps(blob["human"], indent=2), encoding="utf-8"
        )

    summary["overall"] = {
        "technical": aggregate(all_tech),
        "human": aggregate(all_human),
    }
    soft_deltas = [p["delta_soft"] for p in paired_gaps]
    lit_deltas = [p["delta_literal"] for p in paired_gaps]
    noise_deltas = [p["delta_noise"] for p in paired_gaps]
    summary["paired"] = {
        "n": len(paired_gaps),
        "mean_delta_soft_human_minus_tech": _mean(soft_deltas),
        "mean_delta_literal_human_minus_tech": _mean(lit_deltas),
        "mean_delta_noise_human_minus_tech": _mean(noise_deltas),
        "soft_parity_ok": (
            abs(_mean(soft_deltas) or 99) <= 0.08 if soft_deltas else False
        ),
    }
    (OUT_DIR / "paired_gaps.json").write_text(
        json.dumps(paired_gaps, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {OUT_DIR}")


if __name__ == "__main__":
    main()
