#!/usr/bin/env python3
"""
Register scatter analysis for the controlled corpus.

For each gold graph with technical + lay + textbook_case + forum_post texts:
  - X: text similarity to the technical variant (token Jaccard, ROUGE-L F1)
  - Y: schema-fact coverage vs gold (soft core-triple recall)

Outputs per-record JSON, summary stats, paired Wilcoxon tests, and a scatter PDF.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

from eer import UnifiedDataset
from eer.eval_methods.triple_extraction import score_triple_extraction
from eer.text_layout import source_from_id
from stats_eval_comparisons import wilcoxon_signed_rank

RESEARCH = Path(__file__).resolve().parents[1]
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "register_scatter"
FIG_PATH = RESEARCH.parent / "VLDB27" / "figures" / "register_scatter.pdf"

CONTROLLED_SOURCES = {
    "books",
    "internet",
    "benchmark",
    "generated_hard",
    "generated_easy",
    "generated_med",
}

ALT_REGISTERS = [
    ("human", "lay"),
    ("textbook_case", "textbook-case"),
    ("forum_post", "forum-post"),
]

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def token_jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity in [0, 1]."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _lcs_len(a: List[str], b: List[str]) -> int:
    """Length of longest common subsequence."""
    la, lb = len(a), len(b)
    prev = [0] * (lb + 1)
    for i in range(1, la + 1):
        cur = [0] * (lb + 1)
        for j in range(1, lb + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[lb]


def rouge_l_f1(a: str, b: str) -> float:
    """ROUGE-L F1 on lowercased word tokens."""
    ta = TOKEN_RE.findall(a.lower())
    tb = TOKEN_RE.findall(b.lower())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    lcs = _lcs_len(ta, tb)
    prec = lcs / len(ta)
    rec = lcs / len(tb)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def variant_path(record_id: str, register: str) -> Path:
    src = source_from_id(record_id)
    return RESEARCH / "Dataset" / "texts" / "variants" / register / src / f"{record_id}.txt"


def load_variant(rec, register: str) -> str:
    if register == "human":
        return (rec.load_text(variant="human") or "").strip()
    if register == "technical":
        return (rec.load_text(variant="technical") or "").strip()
    path = variant_path(rec.id, register)
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def soft_coverage(graph, text: str) -> float:
    scored = score_triple_extraction(graph, text, mode="soft")
    return float(scored.get("core_triple_recall_soft") or 0.0)


def mean(xs: List[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


def paired_tests(
    paired: Dict[str, Dict[str, float]], metric: str
) -> Dict[str, Any]:
    """Wilcoxon signed-rank for each register pair on the same gold graphs."""
    regs = [r for r, _ in ALT_REGISTERS]
    out: Dict[str, Any] = {}
    for i, ra in enumerate(regs):
        for rb in regs[i + 1 :]:
            diffs = [
                paired[rid][f"{rb}_{metric}"] - paired[rid][f"{ra}_{metric}"]
                for rid in paired
                if f"{ra}_{metric}" in paired[rid] and f"{rb}_{metric}" in paired[rid]
            ]
            out[f"{ra}_vs_{rb}"] = {
                "metric": metric,
                "mean_delta_b_minus_a": mean(diffs),
                "wilcoxon": wilcoxon_signed_rank(diffs),
                "n": len(diffs),
            }
    return out


def plot_scatter(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Scatter: x = ROUGE-L vs technical, y = soft triple recall."""
    markers = {"lay": "o", "textbook-case": "s", "forum-post": "^"}
    colors = {"lay": "#1f77b4", "textbook-case": "#ff7f0e", "forum-post": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for register, label in ALT_REGISTERS:
        pts = [r for r in rows if r["register"] == label]
        xs = [p["rouge_l_vs_technical"] for p in pts]
        ys = [p["soft_triple_recall"] for p in pts]
        ax.scatter(
            xs,
            ys,
            s=14,
            alpha=0.35,
            marker=markers[label],
            c=colors[label],
            label=f"{label} (n={len(pts)})",
            edgecolors="none",
        )
        ax.scatter(
            [mean(xs)],
            [mean(ys)],
            s=180,
            marker=markers[label],
            c=colors[label],
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )

    ax.scatter([1.0], [mean([r["soft_triple_recall"] for r in rows if r["register"] == "technical"])], 
               s=220, marker="*", c="black", label="technical (ref)", zorder=6)
    ax.set_xlabel("Text similarity to technical (ROUGE-L F1)")
    ax.set_ylabel("Schema-fact coverage (soft core-triple recall)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.axhline(0.70, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0.85, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title("Controlled corpus: wording vs fact preservation (n=526 graphs)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ds = UnifiedDataset.load()
    rows: List[Dict[str, Any]] = []
    paired: Dict[str, Dict[str, float]] = {}

    for rec in ds.with_gold():
        src = rec.source or source_from_id(rec.id)
        if src not in CONTROLLED_SOURCES:
            continue
        tech = load_variant(rec, "technical")
        if not tech:
            continue
        try:
            gold = rec.to_graph()
        except Exception:
            continue
        tech_soft = soft_coverage(gold, tech)
        paired_row: Dict[str, float] = {
            "technical_soft_triple_recall": tech_soft,
            "technical_rouge_l_vs_technical": 1.0,
            "technical_token_jaccard_vs_technical": 1.0,
        }
        rows.append(
            {
                "id": rec.id,
                "source": src,
                "register": "technical",
                "rouge_l_vs_technical": 1.0,
                "token_jaccard_vs_technical": 1.0,
                "soft_triple_recall": round(tech_soft, 4),
            }
        )
        ok = True
        for reg_key, reg_label in ALT_REGISTERS:
            alt = load_variant(rec, reg_key)
            if not alt:
                ok = False
                break
            rouge = round(rouge_l_f1(alt, tech), 4)
            jacc = round(token_jaccard(alt, tech), 4)
            soft = round(soft_coverage(gold, alt), 4)
            paired_row[f"{reg_key}_rouge_l_vs_technical"] = rouge
            paired_row[f"{reg_key}_token_jaccard_vs_technical"] = jacc
            paired_row[f"{reg_key}_soft_triple_recall"] = soft
            rows.append(
                {
                    "id": rec.id,
                    "source": src,
                    "register": reg_label,
                    "rouge_l_vs_technical": rouge,
                    "token_jaccard_vs_technical": jacc,
                    "soft_triple_recall": soft,
                }
            )
        if ok:
            paired[rec.id] = paired_row
        if args.limit and len(paired) >= args.limit:
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "per_record.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary: Dict[str, Any] = {"n_graphs": len(paired), "by_register": {}}
    for _, label in [("technical", "technical"), *[(k, l) for k, l in ALT_REGISTERS]]:
        reg_rows = [r for r in rows if r["register"] == label]
        summary["by_register"][label] = {
            "n": len(reg_rows),
            "rouge_l_vs_technical": {
                "mean": mean([r["rouge_l_vs_technical"] for r in reg_rows]),
            },
            "token_jaccard_vs_technical": {
                "mean": mean([r["token_jaccard_vs_technical"] for r in reg_rows]),
            },
            "soft_triple_recall": {
                "mean": mean([r["soft_triple_recall"] for r in reg_rows]),
            },
        }

    summary["paired_vs_technical"] = {}
    for reg_key, reg_label in ALT_REGISTERS:
        diffs_soft = [
            paired[rid][f"{reg_key}_soft_triple_recall"] - paired[rid]["technical_soft_triple_recall"]
            for rid in paired
        ]
        diffs_rouge = [
            paired[rid][f"{reg_key}_rouge_l_vs_technical"] - 1.0 for rid in paired
        ]
        summary["paired_vs_technical"][reg_label] = {
            "delta_soft_triple_recall": {
                "mean": mean(diffs_soft),
                "wilcoxon": wilcoxon_signed_rank(diffs_soft),
            },
            "delta_rouge_l_vs_technical": {
                "mean": mean(diffs_rouge),
                "wilcoxon": wilcoxon_signed_rank(diffs_rouge),
            },
        }

    summary["paired_across_registers"] = {
        "soft_triple_recall": paired_tests(paired, "soft_triple_recall"),
        "rouge_l_vs_technical": paired_tests(paired, "rouge_l_vs_technical"),
        "token_jaccard_vs_technical": paired_tests(paired, "token_jaccard_vs_technical"),
    }

    # Gate diagnostics: how many alt texts fall below corpus-construction thresholds
    below_soft = {label: 0 for _, label in ALT_REGISTERS}
    below_rel = {label: 0 for _, label in ALT_REGISTERS}
    for rid, prow in paired.items():
        tech_soft = prow["technical_soft_triple_recall"]
        for reg_key, reg_label in ALT_REGISTERS:
            soft = prow[f"{reg_key}_soft_triple_recall"]
            if soft < 0.70:
                below_soft[reg_label] += 1
            rel_floor = max(0.85 * tech_soft, tech_soft - 0.08)
            if soft < rel_floor:
                below_rel[reg_label] += 1
    summary["coverage_gate_failures"] = {
        "absolute_soft_below_0.70": below_soft,
        "relative_floor_violations": below_rel,
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_scatter([r for r in rows if r["register"] != "technical"], FIG_PATH)
    print(json.dumps(summary, indent=2))
    print(f"[ok] artifacts → {OUT_DIR}")
    print(f"[ok] figure → {FIG_PATH}")


if __name__ == "__main__":
    main()
