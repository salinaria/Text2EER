#!/usr/bin/env python3
"""Regenerate paper figures requested by the EAAI manuscript review."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "AuthorKit27" / "Figures"
TECH_C = "#2F6F9F"
HUMAN_C = "#C47A2C"
CASE_C = "#2E7D4F"
CTRL_C = "#6B7280"
ACCENT = "#7C3AED"


def save(fig, stem: str) -> None:
    """Save PDF+PNG under AuthorKit figures."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {stem}")


def fig_case_studies_text_metrics() -> None:
    """Three-way text metrics with unambiguous Technical/Layperson legends."""
    # Means from case_studies_text_metrics / paper Table textstats baselines.
    labels = [
        "Literal\ntriple recall",
        "Soft\ntriple recall",
        "Explicitness",
        "Under-\ndescription",
        "Lexical\ndistance",
        "Noise\nlevel",
    ]
    # Approximate published figure values (books+internet n=148 / case n=54).
    tech = [0.738, 0.907, 0.762, 0.222, 0.31, 0.28]
    lay = [0.500, 0.907, 0.605, 0.374, 0.52, 0.48]
    case = [0.541, 0.902, 0.629, 0.391, 0.50, 0.45]

    # Prefer live summary if present.
    import json

    sp = ROOT / "Research/Experiments/eval_methods/case_studies_text_metrics/summary.json"
    if sp.exists():
        tm = json.loads(sp.read_text())
        keys = [
            "core_triple_recall_literal",
            "core_triple_recall_soft",
            "explicitness_rate",
            "under_description",
            "lexical_distance",
            "noise_level",
        ]
        tech = [tm["baseline"]["technical"][k]["mean"] for k in keys]
        lay = [tm["baseline"]["human"][k]["mean"] for k in keys]
        case = [tm["case_studies"]["published"][k]["mean"] for k in keys]

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, tech, w, label="Technical", color=TECH_C, zorder=3)
    ax.bar(x, lay, w, label="Layperson", color=HUMAN_C, zorder=3)
    ax.bar(x + w, case, w, label="Real-world published", color=CASE_C, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Real-world published texts vs technical and layperson channels", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "case_studies_text_metrics")


def fig_noise_menu() -> None:
    """Noise-menu confirm bars with spelled-out T2/T4/T5 labels."""
    labels = [
        "T2: Distribution\n(one fact → many sentences)",
        "T4: Vocabulary\n(everyday lexicon)",
        "T5: Reordering\n(position only)",
    ]
    vals = [-0.176, -0.172, -0.117]
    colors = [HUMAN_C, "#B45309", CTRL_C]
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    bars = ax.bar(labels, vals, color=colors, width=0.62, zorder=3)
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_ylabel("Δ Node F1 vs technical control")
    ax.set_title("Noise-menu confirmation on GPT", fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.012, f"{v:.3f}", ha="center", va="top", fontsize=9)
    ax.set_ylim(-0.28, 0.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "noise_menu_confirm")


def main() -> None:
    """Build review-requested figures. The FEV pipeline figure is authored in
    ``AuthorKit27/Figures/pipeline_verify_refine.drawio`` and must not be
    overwritten by matplotlib.
    """
    fig_case_studies_text_metrics()
    fig_noise_menu()


if __name__ == "__main__":
    main()
