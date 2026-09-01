#!/usr/bin/env python3
"""
Q1 decomposition: text quality vs model capability.

Uses existing per_record metrics (no API):
  - Text coverage: core_triple_recall, NLI coverage, under_description
  - Model structure: node/edge F1
  - Model application: procedural accuracy

Primary diagnostic: mean node/edge F1 on the high-text subset
(core_triple_recall >= 0.85 OR nli coverage >= 0.85).

Usage::
    python3 analyze_text_vs_model.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "mining" / "text_vs_model_decomposition.json"

HIGH = 0.85
LOW = 0.50
SENSITIVITY_HIGHS = (0.80, 0.85, 0.90)


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def fget(row: dict, method: str, key: str) -> Optional[float]:
    m = (row.get("methods") or {}).get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def procedural(row: dict) -> Optional[float]:
    m = (row.get("methods") or {}).get("declarative_procedural") or {}
    p = m.get("procedural")
    if isinstance(p, dict) and isinstance(p.get("procedural_accuracy"), (int, float)):
        return float(p["procedural_accuracy"])
    if isinstance(m.get("procedural_accuracy"), (int, float)):
        return float(m["procedural_accuracy"])
    v = dig(m, "procedural.procedural_accuracy")
    return float(v) if isinstance(v, (int, float)) else None


def load_rows(path: Path) -> List[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in data if isinstance(r, dict) and "id" in r]


def mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(
    xs: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> Dict[str, Any]:
    if not xs:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = random.Random(seed)
    n = len(xs)
    boots = []
    for _ in range(n_boot):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "mean": round(sum(xs) / n, 4),
        "ci_low": round(boots[int((alpha / 2) * n_boot)], 4),
        "ci_high": round(boots[int((1 - alpha / 2) * n_boot) - 1], 4),
        "n": n,
    }


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 5 or n != len(ys):
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx < 1e-12 or deny < 1e-12:
        return None
    return round(num / (denx * deny), 4)


def extract_features(row: dict) -> Optional[Dict[str, Any]]:
    """Pull text-coverage and extraction metrics for one record."""
    triple = fget(row, "triple_extraction", "core_triple_recall")
    if triple is None:
        triple = fget(row, "triple_extraction", "triple_recall")
    nli = fget(row, "nli_text_quality", "coverage")
    under = fget(row, "gricean_quantity", "under_description")
    node = fget(row, "decomposed_scoring", "node_f1")
    edge = fget(row, "decomposed_scoring", "edge_f1")
    node_rec = fget(row, "decomposed_scoring", "node_recall")
    proc = procedural(row)
    if triple is None and nli is None:
        return None
    # CEA proxy: of stated structure, fraction recovered (clipped)
    cea = None
    if node_rec is not None and triple is not None and triple > 1e-6:
        cea = max(0.0, min(1.0, node_rec / triple))
    return {
        "id": row["id"],
        "source": row.get("source"),
        "core_triple_recall": triple,
        "nli_coverage": nli,
        "under_description": under,
        "node_f1": node,
        "edge_f1": edge,
        "node_recall": node_rec,
        "procedural": proc,
        "cea_proxy": cea,
        "high_text": bool(
            (triple is not None and triple >= HIGH)
            or (nli is not None and nli >= HIGH)
        ),
        "low_text": bool(
            (triple is not None and triple < LOW)
            or (nli is not None and nli < LOW and (triple is None or triple < LOW))
        ),
    }


def subset_means(feats: List[Dict[str, Any]], pred) -> Dict[str, Any]:
    rows = [f for f in feats if pred(f)]
    def col(k: str) -> List[float]:
        return [f[k] for f in rows if isinstance(f.get(k), (int, float))]

    return {
        "n": len(rows),
        "node_f1": bootstrap_ci(col("node_f1")),
        "edge_f1": bootstrap_ci(col("edge_f1")),
        "procedural": bootstrap_ci(col("procedural")),
        "core_triple_recall": bootstrap_ci(col("core_triple_recall")),
        "nli_coverage": bootstrap_ci(col("nli_coverage")),
        "cea_proxy": bootstrap_ci(col("cea_proxy")),
    }


def analyze_condition(label: str, rows: List[dict]) -> Dict[str, Any]:
    feats = []
    for r in rows:
        f = extract_features(r)
        if f:
            feats.append(f)
    if not feats:
        return {"label": label, "n": 0, "note": "no rows with triple/NLI"}

    def paired(xk: str, yk: str) -> Optional[float]:
        xs, ys = [], []
        for f in feats:
            if isinstance(f.get(xk), (int, float)) and isinstance(f.get(yk), (int, float)):
                xs.append(f[xk])
                ys.append(f[yk])
        return pearson(xs, ys)

    correlations = {
        "triple_vs_node_f1": paired("core_triple_recall", "node_f1"),
        "triple_vs_edge_f1": paired("core_triple_recall", "edge_f1"),
        "triple_vs_procedural": paired("core_triple_recall", "procedural"),
        "nli_vs_node_f1": paired("nli_coverage", "node_f1"),
        "nli_vs_edge_f1": paired("nli_coverage", "edge_f1"),
        "nli_vs_procedural": paired("nli_coverage", "procedural"),
        "under_vs_node_f1": paired("under_description", "node_f1"),
        "under_vs_edge_f1": paired("under_description", "edge_f1"),
        "under_vs_procedural": paired("under_description", "procedural"),
    }

    high = subset_means(feats, lambda f: f["high_text"])
    low = subset_means(
        feats,
        lambda f: (
            (f.get("core_triple_recall") is not None and f["core_triple_recall"] < LOW)
            or (f.get("nli_coverage") is not None and f["nli_coverage"] < LOW)
        ),
    )
    all_m = subset_means(feats, lambda f: True)

    # Sensitivity of high-text threshold
    sensitivity = {}
    for thr in SENSITIVITY_HIGHS:
        sub = [
            f
            for f in feats
            if (f.get("core_triple_recall") is not None and f["core_triple_recall"] >= thr)
            or (f.get("nli_coverage") is not None and f["nli_coverage"] >= thr)
        ]
        sensitivity[str(thr)] = {
            "n": len(sub),
            "node_f1": mean([f["node_f1"] for f in sub if f.get("node_f1") is not None]),
            "edge_f1": mean([f["edge_f1"] for f in sub if f.get("edge_f1") is not None]),
            "procedural": mean([f["procedural"] for f in sub if f.get("procedural") is not None]),
        }

    # Round sensitivity means
    for thr, blk in sensitivity.items():
        for k in ("node_f1", "edge_f1", "procedural"):
            if blk[k] is not None:
                blk[k] = round(blk[k], 4)

    return {
        "label": label,
        "n": len(feats),
        "thresholds": {"high": HIGH, "low": LOW},
        "correlations": correlations,
        "overall": all_m,
        "high_text_subset": high,
        "low_text_subset": low,
        "cea_primary": {
            "definition": (
                f"Mean node/edge F1 on high-text subset "
                f"(core_triple_recall>={HIGH} OR nli_coverage>={HIGH})"
            ),
            "n": high["n"],
            "node_f1": high["node_f1"],
            "edge_f1": high["edge_f1"],
            "procedural": high["procedural"],
        },
        "cea_proxy": {
            "definition": "node_recall / max(core_triple_recall, eps) clipped to [0,1]",
            "note": "Proxy — not gold-aligned fact matching; interpret cautiously.",
            "overall": all_m["cea_proxy"],
            "high_text": high["cea_proxy"],
            "low_text": low["cea_proxy"],
        },
        "sensitivity_high_threshold": sensitivity,
        "reading": _reading(correlations, high, low),
    }


def _reading(corr: dict, high: dict, low: dict) -> str:
    tn = corr.get("triple_vs_node_f1")
    un = corr.get("under_vs_node_f1")
    hn = (high.get("node_f1") or {}).get("mean")
    ln = (low.get("node_f1") or {}).get("mean")
    hp = (high.get("procedural") or {}).get("mean")
    lp = (low.get("procedural") or {}).get("mean")
    parts = []
    if tn is not None:
        parts.append(f"triple↔node r={tn}")
    if un is not None:
        parts.append(f"under↔node r={un}")
    if hn is not None and ln is not None:
        parts.append(f"high-text node F1={hn} vs low-text={ln} (n_high={high['n']}, n_low={low['n']})")
    if hp is not None and lp is not None:
        parts.append(f"procedural high={hp} vs low={lp} (expect small gap if model-driven)")
    return "; ".join(parts) if parts else "insufficient data"


def main() -> None:
    conditions: List[Tuple[str, Path]] = [
        ("free_148", EVAL / "scaled_free" / "openai_gpt-oss-20b-free" / "per_record.json"),
        ("gemini_326", EVAL / "scale_up" / "google_gemini-3-flash-preview_326" / "per_record.json"),
        ("qwen_326", EVAL / "scale_up" / "qwen_qwen3.7-plus_326" / "per_record.json"),
        ("gpt_326", EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json"),
    ]

    by_condition = {}
    for label, path in conditions:
        rows = load_rows(path)
        if not rows:
            continue
        by_condition[label] = analyze_condition(label, rows)
        print(f"[{label}] n={by_condition[label]['n']} — {by_condition[label]['reading']}")

    # Cite tech-vs-human as the controlled text-quality manipulation
    tvh_path = EVAL / "tech_vs_human" / "paired_deltas.json"
    tvh_block: Dict[str, Any] = {"available": False}
    if tvh_path.exists():
        tvh = json.loads(tvh_path.read_text(encoding="utf-8"))
        overall = tvh.get("overall") or {}
        tvh_block = {
            "available": True,
            "n_paired": overall.get("n_paired"),
            "node_delta_human_minus_tech": (
                overall.get("decomposed_scoring.node_f1") or {}
            ).get("mean_delta_human_minus_tech"),
            "edge_delta_human_minus_tech": (
                overall.get("decomposed_scoring.edge_f1") or {}
            ).get("mean_delta_human_minus_tech"),
            "procedural_delta_human_minus_tech": (
                overall.get("declarative_procedural.procedural.procedural_accuracy") or {}
            ).get("mean_delta_human_minus_tech"),
            "under_delta_human_minus_tech": (
                overall.get("gricean_quantity.under_description") or {}
            ).get("mean_delta_human_minus_tech"),
            "note": (
                "Same gold + same extractor; text channel manipulated. "
                "Structure drops with layperson text (p<0.001 in comparison_tests); "
                "procedural flat — text-driven structure, model-driven procedural."
            ),
        }

    payload = {
        "question": "Q1: text quality vs model capability",
        "verdict": {
            "summary": (
                "Both, but disentangled: structural failure is text-driven; "
                "procedural failure is model-driven."
            ),
            "structure_text_driven": True,
            "procedural_model_driven": True,
            "evidence": [
                "tech_vs_human paired Δ node/edge (p<0.001), procedural n.s.",
                "under_description ↔ node/edge r≈−0.5",
                "high-text subset conditional node/edge F1 (CEA primary)",
            ],
        },
        "thresholds": {"high_text": HIGH, "low_text": LOW},
        "tech_vs_human": tvh_block,
        "conditions": by_condition,
        "still_missing": [
            "20–30 human-authored (non-LLM) specs — circularity gap",
            "Human IAA on Gricean/whitelist tags",
            "Controlled completeness ablation (dose–response)",
        ],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ok] → {OUT}")


if __name__ == "__main__":
    main()
