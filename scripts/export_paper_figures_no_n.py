#!/usr/bin/env python3
"""Regenerate polished VLDB paper figures without sample-size annotations."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "VLDB27" / "figures"
TECH = "#2563EB"
HUMAN = "#D97706"
CASE = "#059669"
CTRL = "#64748B"
ACC = "#7C3AED"
GRID = "#E5E7EB"
TEXT = "#111827"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
    }
)


def save(fig, stem: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", dpi=240, bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {stem}")


def style_axis(ax) -> None:
    """Apply the shared VLDB visual style to one chart axis."""
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(length=0)


def label_bars(ax, bars, fmt: str = "{:.2f}") -> None:
    """Add compact numeric labels above bars for camera-ready readability."""
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.025,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=TEXT,
        )


def fig_rewrite_pilot() -> None:
    """High-cost transforms: raw vs rewrite node under gold-checklist scaffold."""
    labels = ["T1", "T2", "T3", "T4", "T5", "T6"]
    raw = [0.671, 0.649, 0.670, 0.662, 0.816, 0.672]
    rew = [0.965, 0.920, 0.952, 0.941, 0.947, 0.948]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    bars_raw = ax.bar(x - w / 2, raw, w, label="Noisy input", color=HUMAN, zorder=3)
    bars_rew = ax.bar(x + w / 2, rew, w, label="After rewrite (scaffold)", color=TECH, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Node F1")
    ax.set_title("Oracle rewrite succeeds only with leaked gold facts", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    style_axis(ax)
    label_bars(ax, bars_raw)
    label_bars(ax, bars_rew)
    fig.tight_layout()
    save(fig, "rewrite_pilot_node")


def fig_q2_scale() -> None:
    """Baseline vs refined procedural by source (scale cohort)."""
    labels = ["Instructional", "Web", "Synth. hard", "Overall"]
    base = [0.500, 0.470, 0.673, 0.548]
    ref = [0.958, 0.930, 0.925, 0.938]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    bars_base = ax.bar(x - w / 2, base, w, label="Baseline", color=CTRL, zorder=3)
    bars_ref = ax.bar(x + w / 2, ref, w, label="Verify-then-refine", color=CASE, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Procedural accuracy")
    ax.set_title("Analysis-only V-T-R repairs procedure", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    style_axis(ax)
    label_bars(ax, bars_base)
    label_bars(ax, bars_ref)
    fig.tight_layout()
    save(fig, "q2_scale_procedural")


def fig_paper_summary() -> None:
    """Compact multi-result summary strip without sample sizes."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)

    # Panel 1: full corpus procedural gap style
    ax = axes[0]
    bars = ax.bar(
        ["Node F1", "Procedural"],
        [0.785, 0.52],
        color=[TECH, HUMAN],
        width=0.55,
        zorder=3,
    )
    ax.set_ylim(0, 1.12)
    ax.set_title("Structure vs constraints", fontweight="bold")
    ax.set_ylabel("Score")
    style_axis(ax)
    label_bars(ax, bars)

    # Panel 2: rewrite ablation
    ax = axes[1]
    bars = ax.bar(
        ["Raw", "With\ngold", "No\ngold"],
        [0.825, 0.965, 0.743],
        color=[CTRL, TECH, HUMAN],
        width=0.6,
        zorder=3,
    )
    ax.set_ylim(0, 1.12)
    ax.set_title("Rewrite leakage", fontweight="bold")
    style_axis(ax)
    label_bars(ax, bars)

    # Panel 3: Q2
    ax = axes[2]
    bars = ax.bar(
        ["Baseline", "Refined"],
        [0.548, 0.938],
        color=[CTRL, CASE],
        width=0.55,
        zorder=3,
    )
    ax.set_ylim(0, 1.12)
    ax.set_title("Analysis-only V-T-R", fontweight="bold")
    style_axis(ax)
    label_bars(ax, bars)

    fig.suptitle("Diagnostic signals in requirements-to-EER", fontweight="bold", y=1.03)
    fig.tight_layout()
    save(fig, "paper_results_summary")


def fig_fev_transfer() -> None:
    """FEV vs raw procedural/node transfer across TTD sources."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eer.source_names import display_name

    keys = ["books", "internet", "generated_hard", "benchmark", "case_studies"]
    labels = [display_name(k) for k in keys]
    proc_raw = [0.550, 0.425, 0.667, 0.471, 0.528]
    proc_fev = [0.925, 0.900, 0.817, 0.706, 0.836]
    node_raw = [0.787, 0.870, 0.986, 0.794, 0.778]
    node_fev = [0.834, 0.870, 0.986, 0.756, 0.842]
    x = np.arange(len(labels))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    legend_handles = None
    for ax, raw, fev, ylab, title in (
        (axes[0], proc_raw, proc_fev, "Procedural accuracy", "Procedure improves broadly"),
        (axes[1], node_raw, node_fev, "Node F1", "Structure is more mixed"),
    ):
        bars_raw = ax.bar(x - w / 2, raw, w, label="Raw", color=CTRL, zorder=3)
        bars_fev = ax.bar(x + w / 2, fev, w, label="FEV", color=CASE, zorder=3)
        if legend_handles is None:
            legend_handles = (bars_raw[0], bars_fev[0])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=12, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold")
        style_axis(ax)
        label_bars(ax, bars_raw)
        label_bars(ax, bars_fev)
    fig.legend(legend_handles, ["Raw", "FEV"], frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fev_transfer_sources")


def fig_tech_vs_lay() -> None:
    """Technical vs lay soft fact F1 on paired hard cohort (compact, legend below)."""
    data_path = (
        ROOT
        / "Research"
        / "Experiments"
        / "eval_methods"
        / "tech_vs_human_paraphrase_v1"
        / "exact_vs_soft_tech_human.json"
    )
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    models = [
        ("Llama 8B", "llama"),
        ("Gemini Flash", "gemini"),
        ("GPT-5.3", "gpt"),
    ]
    tech_vals = []
    lay_vals = []
    for _, key in models:
        means = payload["models"][key]["summary"]["means"]
        tech_vals.append(float(means["technical"]["soft_f1"]))
        lay_vals.append(float(means["human"]["soft_f1"]))

    x = np.arange(len(models))
    w = 0.34
    fig, ax = plt.subplots(figsize=(4.6, 2.55))
    bars_tech = ax.bar(
        x - w / 2,
        tech_vals,
        w,
        label="Technical",
        color=TECH,
        zorder=3,
    )
    bars_lay = ax.bar(
        x + w / 2,
        lay_vals,
        w,
        label="Lay paraphrase",
        color=HUMAN,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=8)
    ax.set_ylabel("Soft fact F1", fontsize=8)
    ax.set_ylim(0, 0.92)
    ax.set_title("Technical register preserves more facts", fontweight="bold", fontsize=9)
    style_axis(ax)
    for bars in (bars_tech, bars_lay):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=TEXT,
            )
    fig.legend(
        [bars_tech[0], bars_lay[0]],
        ["Technical", "Lay paraphrase"],
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "tech_vs_lay_soft_f1")


def fig_scale_compliance() -> None:
    """Direct vs FEV procedural compliance by gold schema size band (pooled corpus)."""
    data_path = (
        ROOT
        / "Research"
        / "Experiments"
        / "eval_methods"
        / "mining"
        / "size_vs_baseline_fev_analysis.json"
    )
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    bl = payload["baseline_full"]["by_band"]
    fev = payload["fev_full"]["by_band"]
    labels = ["Small", "Medium", "Large"]
    keys = ["small", "medium", "large"]
    direct = [bl[k]["baseline_procedural"] for k in keys]
    fev_rc = [fev[k]["fev_procedural"] for k in keys]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(
        x,
        direct,
        marker="o",
        markersize=8.0,
        linewidth=2.4,
        color=CTRL,
        label="Baseline",
        zorder=3,
    )
    ax.plot(
        x,
        fev_rc,
        marker="s",
        markersize=8.0,
        linewidth=2.4,
        color=CASE,
        label="FEV",
        zorder=3,
    )
    for xi, val in zip(x, direct):
        ax.text(xi, val + 0.022, f"{val:.2f}", ha="center", va="bottom", fontsize=11, color=CTRL)
    for xi, val in zip(x, fev_rc):
        ax.text(xi, val - 0.028, f"{val:.2f}", ha="center", va="top", fontsize=11, color=CASE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Headline EER-RC", fontsize=13)
    ax.set_ylim(0.30, 0.82)
    ax.set_title("Rule compliance vs.\\ schema size", fontweight="bold", fontsize=13)
    style_axis(ax)
    ax.legend(
        frameon=False,
        fontsize=11,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    fig.subplots_adjust(bottom=0.24)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "scale_compliance.pdf", dpi=240, bbox_inches="tight")
    fig.savefig(FIGS / "scale_compliance.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[ok] scale_compliance")


def main() -> None:
    fig_rewrite_pilot()
    fig_q2_scale()
    fig_paper_summary()
    fig_fev_transfer()
    fig_tech_vs_lay()
    fig_scale_compliance()


if __name__ == "__main__":
    main()
