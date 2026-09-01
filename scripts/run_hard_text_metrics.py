#!/usr/bin/env python3
"""
Challenge-1 text metrics (+ channel θ + style) for Graphviz hard dual texts.

Offline / no extract. Scores technical and human channels for source=generated_hard.

Usage::
    python3 run_hard_text_metrics.py
    python3 run_hard_text_metrics.py --limit 10
    python3 run_hard_text_metrics.py --use-nli   # optional DeBERTa NLI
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
from eer.eval_methods.suite import EvalContext, run_all_methods
from eer.style_verify import score_style

RESEARCH = Path(__file__).resolve().parents[1]
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "generated_hard_text_metrics"

TEXT_METHODS = [
    "triple_extraction",
    "nli_text_quality",
    "gricean_quantity",
]

# Flat keys to aggregate from method dicts / channel / style
SUMMARY_KEYS = [
    ("triple_extraction", "core_triple_recall"),
    ("triple_extraction", "triple_recall"),
    ("nli_text_quality", "coverage"),
    ("nli_text_quality", "contradiction_rate"),
    ("nli_text_quality", "neutral_rate"),
    ("nli_text_quality", "text_hallucination_count"),
    ("gricean_quantity", "under_description"),
    ("gricean_quantity", "over_description"),
    ("gricean_quantity", "quantity_score"),
    ("gricean_quantity", "structural_omission_rate"),
    ("channel", "explicitness_rate"),
    ("channel", "world_knowledge_rate"),
    ("channel", "absent_rate"),
    ("channel", "lexical_distance"),
    ("channel", "discourse_scatter"),
    ("channel", "noise_level"),
    ("style", "burstiness"),
    ("style", "function_word_entropy"),
    ("style", "sentence_length_variance"),
    ("style", "llm_likeness"),
]


def _mean(xs: List[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


def _median(xs: List[float]) -> Optional[float]:
    return round(statistics.median(xs), 4) if xs else None


def score_one(
    graph,
    text: str,
    use_nli: bool,
) -> Dict[str, Any]:
    """Run Challenge-1 methods plus channel and style on one (G, T) pair."""
    ctx = EvalContext(gold=graph, text=text, predicted=None, use_nli=use_nli)
    methods = run_all_methods(ctx, methods=TEXT_METHODS)
    ch = measure_channel(text, graph, use_nli=use_nli)
    ch_dict = ch.to_dict()
    ch_dict["noise_level"] = ch.noise_level
    # Drop bulky per-fact list from summary artifacts
    ch_dict.pop("fact_details", None)
    style = score_style(text).to_dict()
    words = len(text.split())
    return {
        "n_words": words,
        "n_chars": len(text),
        "methods": methods,
        "channel": ch_dict,
        "style": style,
    }


def dig(row: Dict[str, Any], group: str, key: str) -> Optional[float]:
    """Pull a numeric metric from a scored row."""
    if group == "channel":
        v = (row.get("channel") or {}).get(key)
    elif group == "style":
        v = (row.get("style") or {}).get(key)
    else:
        v = ((row.get("methods") or {}).get(group) or {}).get(key)
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean/median tables for one channel (technical or human)."""
    out: Dict[str, Any] = {"n": len(rows)}
    for group, key in SUMMARY_KEYS:
        vals = [v for r in rows if (v := dig(r, group, key)) is not None]
        out[f"{group}.{key}"] = {
            "mean": _mean(vals),
            "median": _median(vals),
            "n": len(vals),
        }
    words = [r["n_words"] for r in rows if isinstance(r.get("n_words"), int)]
    out["n_words"] = {"mean": _mean(words), "median": _median(words), "n": len(words)}
    style_pass = [
        1.0 if (r.get("style") or {}).get("passes") else 0.0 for r in rows if r.get("style")
    ]
    out["style.pass_rate"] = {"mean": _mean(style_pass), "n": len(style_pass)}
    high_text = 0
    for r in rows:
        tr = dig(r, "triple_extraction", "core_triple_recall")
        cov = dig(r, "nli_text_quality", "coverage")
        if (tr is not None and tr >= 0.85) or (cov is not None and cov >= 0.85):
            high_text += 1
    out["high_text_rate"] = round(high_text / len(rows), 4) if rows else None
    out["high_text_n"] = high_text
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="0 = all generated_hard")
    ap.add_argument(
        "--use-nli",
        action="store_true",
        help="Use transformer NLI (default: span-match, matches scaled evals)",
    )
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    ds = UnifiedDataset.load()
    recs = [r for r in ds.records if r.source == "generated_hard"]
    recs.sort(key=lambda r: r.id)
    if args.limit and args.limit > 0:
        recs = recs[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"[*] generated_hard n={len(recs)}  use_nli={args.use_nli}  → {OUT_DIR}",
        flush=True,
    )

    tech_rows: List[Dict[str, Any]] = []
    human_rows: List[Dict[str, Any]] = []
    fails: List[Dict[str, str]] = []

    t0 = time.time()
    for i, rec in enumerate(recs, 1):
        try:
            gold = rec.to_graph()
        except Exception as exc:
            fails.append({"id": rec.id, "error": f"graph: {exc}"[:200]})
            print(f"[{i}/{len(recs)}] FAIL graph {rec.id}", flush=True)
            continue

        tech_text = rec.load_text(variant="technical") or rec.load_text() or ""
        human_text = rec.load_text(variant="human") or ""
        print(f"[{i}/{len(recs)}] {rec.id}", flush=True)

        if tech_text.strip():
            try:
                scored = score_one(gold, tech_text, use_nli=args.use_nli)
                tech_rows.append({"id": rec.id, "channel_name": "technical", **scored})
                print(
                    f"  tech  words={scored['n_words']}  "
                    f"triple={dig(scored, 'triple_extraction', 'core_triple_recall')}  "
                    f"under={dig(scored, 'gricean_quantity', 'under_description')}",
                    flush=True,
                )
            except Exception as exc:
                fails.append({"id": rec.id, "error": f"tech: {exc}"[:200]})
                print(f"  tech FAIL {exc}", flush=True)
        else:
            fails.append({"id": rec.id, "error": "missing technical text"})

        if human_text.strip():
            try:
                scored = score_one(gold, human_text, use_nli=args.use_nli)
                human_rows.append({"id": rec.id, "channel_name": "human", **scored})
                print(
                    f"  human words={scored['n_words']}  "
                    f"triple={dig(scored, 'triple_extraction', 'core_triple_recall')}  "
                    f"under={dig(scored, 'gricean_quantity', 'under_description')}",
                    flush=True,
                )
            except Exception as exc:
                fails.append({"id": rec.id, "error": f"human: {exc}"[:200]})
                print(f"  human FAIL {exc}", flush=True)
        else:
            fails.append({"id": rec.id, "error": "missing human text"})

        if args.sleep:
            time.sleep(args.sleep)

    summary = {
        "source": "generated_hard",
        "n_records": len(recs),
        "use_nli": args.use_nli,
        "nli_backend": "transformer" if args.use_nli else "span_match",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_fail": len(fails),
        "fails": fails[:50],
        "technical": aggregate(tech_rows),
        "human": aggregate(human_rows),
        "comparison_note": (
            "Books+internet technical (n=148, scaled_free gpt-oss): "
            "core_triple_recall≈0.738, NLI coverage≈0.762, under_description≈0.222, "
            "quantity_score≈0.524."
        ),
        "methods": TEXT_METHODS + ["channel", "style"],
    }

    (OUT_DIR / "per_record_technical.json").write_text(
        json.dumps(tech_rows, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "per_record_human.json").write_text(
        json.dumps(human_rows, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in (
        "n_records", "elapsed_sec", "n_fail", "technical", "human"
    )}, indent=2))
    print(f"[ok] → {OUT_DIR}")


if __name__ == "__main__":
    main()
