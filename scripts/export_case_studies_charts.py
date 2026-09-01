#!/usr/bin/env python3
"""
Export case-studies (published real-world) charts for the Complete Report and paper.

Reads live eval / text-metric / Q2 JSON artifacts and writes:
  - Reports/CASE_STUDIES_CHARTS.pdf
  - VLDB27/figures/case_studies_*.{pdf,png}

Usage::
    python3 export_case_studies_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

RESEARCH = Path(__file__).resolve().parents[1]
ROOT = RESEARCH.parent
REPORTS = ROOT / "Reports"
FIGS = ROOT / "VLDB27" / "figures"
PDF_OUT = REPORTS / "CASE_STUDIES_CHARTS.pdf"

TECH_C = "#2563EB"
HUMAN_C = "#D97706"
CASE_C = "#059669"
CTRL_C = "#64748B"
RAW_C = "#B45309"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _mean(methods: Dict[str, Any], meth: str, key: str) -> Optional[float]:
    """Pull a nested method mean from a suite summary.json."""
    block = (methods or {}).get(meth) or {}
    return ((block.get("means") or {}).get(key))


def load_extract_rows() -> List[Dict[str, Any]]:
    """Load scored case-study extract summaries for available models."""
    scale = RESEARCH / "Experiments" / "eval_methods" / "scale_up"
    labels = [
        ("openai_gpt-oss-20b-free_case_studies_54", "gpt-oss-20B"),
        ("meta-llama_llama-3.1-8b-instruct_case_studies_54", "Llama"),
        ("google_gemini-3-flash-preview_case_studies_54", "Gemini"),
        ("qwen_qwen3.7-plus_case_studies_54", "Qwen"),
        ("openai_gpt-5.3-chat_case_studies_54", "GPT-class"),
    ]
    rows = []
    for slug, name in labels:
        sp = scale / slug / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        m = s.get("methods") or {}
        rows.append(
            {
                "model": name,
                "n": s.get("n_evaluated"),
                "node": _mean(m, "decomposed_scoring", "node_f1"),
                "edge": _mean(m, "decomposed_scoring", "edge_f1"),
                "proc": _mean(m, "declarative_procedural", "procedural.procedural_accuracy"),
                "query": _mean(m, "downstream_queries", "query_support_rate"),
            }
        )
    return rows


def load_full_corpus_compare() -> Dict[str, Dict[str, float]]:
    """Load ×326 means for models that also have case-study evals."""
    scale = RESEARCH / "Experiments" / "eval_methods" / "scale_up"
    out: Dict[str, Dict[str, float]] = {}
    for slug, name in [
        ("google_gemini-3-flash-preview_326", "Gemini"),
        ("qwen_qwen3.7-plus_326", "Qwen"),
        ("openai_gpt-5.3-chat_326", "GPT-class"),
    ]:
        sp = scale / slug / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        m = s.get("methods") or {}
        out[name] = {
            "node": _mean(m, "decomposed_scoring", "node_f1") or 0.0,
            "edge": _mean(m, "decomposed_scoring", "edge_f1") or 0.0,
            "proc": _mean(m, "declarative_procedural", "procedural.procedural_accuracy") or 0.0,
        }
    return out


def load_text_metrics() -> Dict[str, Any]:
    """Load published vs tech/lay offline text metrics."""
    p = RESEARCH / "Experiments" / "eval_methods" / "case_studies_text_metrics" / "summary.json"
    return json.loads(p.read_text())


def load_q2(model_slug: str = "google_gemini-3-flash-preview") -> Optional[Dict[str, Any]]:
    """Load Q2 summary for case_studies_54.

    Failed refine rows (error-only objects) are zero-filled so means stay over
    the full attempted n=54, matching paper tables.
    """
    root = (
        RESEARCH
        / "Experiments"
        / "eval_methods"
        / "q2_verify_refine"
        / model_slug
        / "case_studies_54"
    )
    pr = root / "per_record.json"
    rows = json.loads(pr.read_text()) if pr.exists() else []
    if not rows:
        return None

    def _get(r: Dict[str, Any], *path: str, default: float = 0.0) -> float:
        cur: Any = r
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        try:
            return float(cur) if cur is not None else default
        except (TypeError, ValueError):
            return default

    def path_mean(a: str, b: str) -> float:
        return float(np.mean([_get(r, a, b, default=0.0) for r in rows]))

    dp = [
        _get(
            r,
            "delta_procedural",
            default=_get(r, "refined", "procedural") - _get(r, "baseline", "procedural"),
        )
        for r in rows
    ]
    dn = [
        _get(
            r,
            "delta_node_f1",
            default=_get(r, "refined", "node_f1") - _get(r, "baseline", "node_f1"),
        )
        for r in rows
    ]

    def usd(xs: List[float]) -> List[int]:
        u = sum(1 for d in xs if d > 1e-9)
        d = sum(1 for d in xs if d < -1e-9)
        return [u, len(xs) - u - d, d]

    out = {
        "n": len(rows),
        "means": {
            "baseline_procedural": path_mean("baseline", "procedural"),
            "refined_procedural": path_mean("refined", "procedural"),
            "delta_procedural": float(np.mean(dp)),
            "baseline_node_f1": path_mean("baseline", "node_f1"),
            "refined_node_f1": path_mean("refined", "node_f1"),
            "delta_node_f1": float(np.mean(dn)),
            "baseline_edge_f1": path_mean("baseline", "edge_f1"),
            "refined_edge_f1": path_mean("refined", "edge_f1"),
        },
        "procedural_up_same_down": usd(dp),
        "node_up_same_down": usd(dn),
    }
    return out


def save_fig(fig, stem: str, pdf: Optional[PdfPages] = None) -> None:
    """Save figure to AuthorKit Figures as pdf+png and optionally into multi-page PDF."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=150, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_text_metrics(tm: Dict[str, Any], pdf: PdfPages) -> None:
    """Bar chart: tech vs lay vs published case studies on key text metrics."""
    tech = tm["baseline"]["technical"]
    lay = tm["baseline"]["human"]
    case = tm["case_studies"]["published"]

    metrics = [
        ("Literal triple recall", "core_triple_recall_literal"),
        ("Soft triple recall", "core_triple_recall_soft"),
        ("Explicitness", "explicitness_rate"),
        ("Under-description", "under_description"),
        ("Lexical distance", "lexical_distance"),
        ("Noise level", "noise_level"),
    ]
    labels = [m[0] for m in metrics]
    tvals = [tech[k]["mean"] for _, k in metrics]
    lvals = [lay[k]["mean"] for _, k in metrics]
    cvals = [case[k]["mean"] for _, k in metrics]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, tvals, w, label="Technical", color=TECH_C, zorder=3)
    ax.bar(x, lvals, w, label="Layperson", color=HUMAN_C, zorder=3)
    ax.bar(x + w, cvals, w, label="Published instructional", color=CASE_C, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Published instructional texts vs technical / layperson metrics", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "case_studies_text_metrics", pdf)


def page_extract(rows: List[Dict[str, Any]], pdf: PdfPages) -> None:
    """Grouped bars for node/edge/procedural/query across models."""
    if not rows:
        return
    models = [r["model"] for r in rows]
    metrics = [("Node F1", "node"), ("Edge F1", "edge"), ("Procedural", "proc"), ("Query", "query")]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(models))
    w = 0.18
    colors = [TECH_C, CASE_C, HUMAN_C, RAW_C]
    for i, (lab, key) in enumerate(metrics):
        vals = [r[key] or 0.0 for r in rows]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=colors[i], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Extraction on real-world published requirements", fontweight="bold")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    fig.text(
        0.01,
        0.01,
        "Node F1 ≈ full technical corpus; procedural remains the weak axis. "
        "Source: scale_up/*_case_studies_54/ · §5.24",
        fontsize=7,
        color="#888888",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, "case_studies_extract", pdf)


def page_vs_full(
    rows: List[Dict[str, Any]], full: Dict[str, Dict[str, float]], pdf: PdfPages
) -> None:
    """Side-by-side case studies vs ×326 for overlapping strong models."""
    names = [r["model"] for r in rows if r["model"] in full]
    if not names:
        return
    case_map = {r["model"]: r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.6), sharey=True)
    for ax, key, title in zip(
        axes,
        ["node", "edge", "proc"],
        ["Node F1", "Edge F1", "Procedural"],
    ):
        x = np.arange(len(names))
        w = 0.35
        ax.bar(
            x - w / 2,
            [full[n][key] for n in names],
            w,
            label="Full technical corpus",
            color=TECH_C,
            zorder=3,
        )
        ax.bar(
            x + w / 2,
            [case_map[n][key] or 0.0 for n in names],
            w,
            label="Real-world published",
            color=CASE_C,
            zorder=3,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Real-world published requirements vs full technical corpus", fontweight="bold", y=1.02)
    fig.text(
        0.01,
        -0.02,
        "Published requirements are not harder for node F1; procedural stays weak on both slices.",
        fontsize=7,
        color="#888888",
    )
    fig.tight_layout()
    save_fig(fig, "case_studies_vs_full", pdf)


def page_q2_compare(q2_map: Dict[str, Dict[str, Any]], pdf: PdfPages) -> None:
    """Absolute baseline vs refined procedural for all case-study Q2 models."""
    items = [(n, q) for n, q in q2_map.items() if q]
    if not items:
        return
    # Grouped procedural baseline/refined across models
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    names = [n for n, _ in items]
    x = np.arange(len(names))
    w = 0.35
    base = [q["means"]["baseline_procedural"] for _, q in items]
    ref = [q["means"]["refined_procedural"] for _, q in items]
    bars_base = ax.bar(x - w / 2, base, w, label="Baseline", color=CTRL_C, zorder=3)
    bars_ref = ax.bar(x + w / 2, ref, w, label="Verify-then-refine", color=CASE_C, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Procedural accuracy")
    ax.set_title("Analysis-only V-T-R improves procedure on published requirements", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for i, (_, q) in enumerate(items):
        d = q["means"]["delta_procedural"]
        ax.text(i, max(base[i], ref[i]) + 0.045, f"{d:+.2f}", ha="center", fontsize=8, color="#111827")
    for bars in (bars_base, bars_ref):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=7, color="#111827")
    fig.tight_layout()
    save_fig(fig, "case_studies_q2_compare", pdf)


def page_q2(q2: Dict[str, Any], pdf: PdfPages, title_suffix: str = "Gemini") -> None:
    """Baseline vs refined procedural/node for case-study Q2."""
    m = q2["means"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
    for ax, keys, title, colors in [
        (
            axes[0],
            ("baseline_procedural", "refined_procedural"),
            f"Procedural (Δ {m['delta_procedural']:+.3f})",
            (CTRL_C, CASE_C),
        ),
        (
            axes[1],
            ("baseline_node_f1", "refined_node_f1"),
            f"Node F1 (Δ {m['delta_node_f1']:+.3f})",
            (CTRL_C, TECH_C),
        ),
    ]:
        vals = [m[keys[0]], m[keys[1]]]
        bars = ax.bar(["Baseline", "Refined"], vals, color=colors, zorder=3, width=0.55)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    usd = q2.get("procedural_up_same_down") or [0, 0, 0]
    fig.suptitle(
        f"Verify-then-refine on real-world published requirements ({title_suffix})",
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.01,
        -0.02,
        f"Procedural up/same/down = {usd[0]}/{usd[1]}/{usd[2]}.",
        fontsize=7,
        color="#888888",
    )
    fig.tight_layout()
    save_fig(fig, "case_studies_q2_procedural", pdf)


def main() -> None:
    """Build multi-page PDF and individual paper figures from live artifacts."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    tm = load_text_metrics()
    rows = load_extract_rows()
    full = load_full_corpus_compare()
    q2_map = {
        "Llama": load_q2("meta-llama_llama-3.1-8b-instruct"),
        "Gemini": load_q2("google_gemini-3-flash-preview"),
        "Qwen": load_q2("qwen_qwen3.7-plus"),
        "GPT-class": load_q2("openai_gpt-5.3-chat"),
    }
    q2 = q2_map.get("Gemini")

    with PdfPages(PDF_OUT) as pdf:
        page_text_metrics(tm, pdf)
        page_extract(rows, pdf)
        page_vs_full(rows, full, pdf)
        if q2:
            page_q2(q2, pdf, "Gemini")
        page_q2_compare(q2_map, pdf)

    print(f"[ok] wrote {PDF_OUT} ({PDF_OUT.stat().st_size // 1024} KB)")
    print(f"[ok] figures in {FIGS}")
    print(f"[ok] extract models plotted: {[r['model'] for r in rows]}")


if __name__ == "__main__":
    main()
