#!/usr/bin/env python3
"""Regenerate VLDB figures from authored draw.io sources and chart exporters."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VLDB = ROOT / "VLDB27" / "figures"
TECH_C = "#2563EB"
HUMAN_C = "#D97706"
CASE_C = "#059669"
CTRL_C = "#64748B"
GRID_C = "#E5E7EB"
TEXT_C = "#111827"
SUBTLE_C = "#F8FAFC"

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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_C,
        "grid.linewidth": 0.7,
    }
)


def save(fig, stem: str) -> None:
    VLDB.mkdir(parents=True, exist_ok=True)
    fig.savefig(VLDB / f"{stem}.pdf", dpi=220, bbox_inches="tight")
    fig.savefig(VLDB / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {VLDB / stem}")


def export_drawio(stem: str) -> None:
    """Export an authored ``.drawio`` file to PDF/PNG without overwriting the source."""
    src = VLDB / f"{stem}.drawio"
    if not src.exists():
        raise FileNotFoundError(f"Missing authored draw.io source: {src}")
    pdf = VLDB / f"{stem}.pdf"
    png = VLDB / f"{stem}.png"
    subprocess.run(
        ["npx", "--yes", "draw.io-export", str(src), "-o", str(pdf)],
        check=True,
        cwd=ROOT,
    )
    if shutil.which("pdftoppm"):
        subprocess.run(
            ["pdftoppm", "-png", "-singlefile", str(pdf), str(VLDB / stem)],
            check=True,
        )
    elif shutil.which("convert"):
        subprocess.run(
            ["convert", f"{pdf}[0]", str(png)],
            check=True,
        )
    print(f"[ok] exported {src.name} -> {pdf.name}")


def style_axis(ax) -> None:
    """Apply the shared VLDB chart style to one axis."""
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(length=0)


def label_bars(ax, bars, y_offset: float, x_nudge: float = 0.0, fontsize: float = 8.5) -> None:
    """Place score labels on or above bars, avoiding overlap on similar high values."""
    for bar in bars:
        height = bar.get_height()
        cx = bar.get_x() + bar.get_width() / 2 + x_nudge
        if height >= 0.72:
            ax.text(
                cx,
                height / 2,
                f"{height:.2f}",
                ha="center",
                va="center",
                fontsize=fontsize,
                color="white",
                fontweight="bold",
            )
        else:
            ax.text(
                cx,
                height + y_offset,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=TEXT_C,
            )


def fig_case_studies_text_metrics() -> None:
    """Three-way text metrics without internal source annotations."""
    labels = [
        "Literal\ntriple recall",
        "Soft\ntriple recall",
        "Explicitness",
        "Under-\ndescription",
        "Lexical\ndistance",
        "Noise\nlevel",
    ]
    tech = [0.738, 0.905, 0.762, 0.222, 0.31, 0.28]
    lay = [0.500, 0.908, 0.605, 0.374, 0.52, 0.48]
    case = [0.541, 0.902, 0.629, 0.391, 0.50, 0.45]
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

    fig, ax = plt.subplots(figsize=(8.4, 3.65))
    x = np.arange(len(labels))
    w = 0.24
    bars_tech = ax.bar(x - w, tech, w, label="Technical", color=TECH_C, zorder=3)
    bars_lay = ax.bar(x, lay, w, label="Lay", color=HUMAN_C, zorder=3)
    bars_case = ax.bar(x + w, case, w, label="Published", color=CASE_C, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score", fontsize=13)
    ax.legend(frameon=False, fontsize=12, ncol=3, loc="upper right")
    style_axis(ax)
    label_bars(ax, bars_tech, y_offset=0.012, x_nudge=-0.03, fontsize=8.5)
    label_bars(ax, bars_lay, y_offset=0.055, x_nudge=0.0, fontsize=8.5)
    label_bars(ax, bars_case, y_offset=0.098, x_nudge=0.03, fontsize=8.5)
    fig.subplots_adjust(top=0.96, bottom=0.16)
    save(fig, "case_studies_text_metrics")


def fig_ramakrishnan_4() -> None:
    """Redraw the opening Employees-Departments ER example in a modern style."""
    fig, ax = plt.subplots(figsize=(7.4, 2.55))
    ax.set_xlim(0, 8.8)
    ax.set_ylim(0, 3.15)
    ax.axis("off")
    _panel(ax, (0.10, 0.15), 8.60, 2.85, "#FFFFFF")

    emp = _box(ax, (0.65, 1.25), 1.55, 0.62, "Employees", "#DBEAFE", "#2563EB", fs=9, weight="bold")
    dept = _box(ax, (6.60, 1.25), 1.55, 0.62, "Departments", "#D1FAE5", "#059669", fs=9, weight="bold")
    rel_center = _diamond(ax, (4.40, 1.56), 1.25, 0.82, "Works_In4", "#F5F3FF", "#7C3AED")

    _line(ax, (2.20, 1.56), (3.78, 1.56))
    _line(ax, (5.02, 1.56), (6.60, 1.56))

    attrs = [
        ((0.25, 2.20), "ssn\nPK", "#93C5FD", (1.42, 1.87)),
        ((1.25, 2.43), "name", "#93C5FD", (1.42, 1.87)),
        ((2.15, 2.17), "lot", "#93C5FD", (1.42, 1.87)),
        ((3.35, 2.42), "from", "#C4B5FD", rel_center),
        ((4.55, 2.42), "to", "#C4B5FD", rel_center),
        ((5.62, 2.18), "did\nPK", "#86EFAC", (7.38, 1.87)),
        ((6.70, 2.43), "dname", "#86EFAC", (7.38, 1.87)),
        ((7.65, 2.16), "budget", "#86EFAC", (7.38, 1.87)),
    ]
    for (x, y), label, color, target in attrs:
        center = _pill(ax, (x, y), 0.82, 0.38, label, color)
        _line(ax, center, target, color="#94A3B8", lw=0.9)

    ax.text(
        4.40,
        0.48,
        "Same gold graph, multiple requirement wordings",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#334155",
    )
    save(fig, "ramakrishnan_4")


def fig_failure_channels() -> None:
    """Illustrate the two repair-relevant failure channels in TTD."""
    fig, ax = plt.subplots(figsize=(9.4, 3.2))
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    _panel(ax, (0.08, 0.10), 9.20, 2.95, "#FFFFFF")
    _panel(ax, (2.55, 1.72), 6.45, 0.88, "#FEF2F2")
    _panel(ax, (2.55, 0.72), 6.45, 0.88, "#FFFBEB")
    ax.text(0.28, 2.88, "Same requirement, different failure", fontsize=11.5, fontweight="bold", color=TEXT_C)
    ax.text(0.28, 2.62, "Each employee works in one department", fontsize=8.3, color="#334155")

    _box(ax, (0.28, 1.45), 1.75, 0.88, "Requirement fact", "#EFF6FF", "#BFDBFE", fs=8.0)
    _box(ax, (2.72, 1.92), 2.25, 0.62, "Missing relationship", "#FEE2E2", "#FCA5A5", fs=7.4)
    _box(ax, (2.72, 0.92), 2.25, 0.62, "Wrong cardinality", "#FEF3C7", "#FCD34D", fs=7.4)
    _box(ax, (5.55, 1.92), 3.05, 0.62, "Repair: extract facts", "#DBEAFE", "#93C5FD", fs=7.4)
    _box(ax, (5.55, 0.92), 3.05, 0.62, "Repair: apply EER rule", "#D1FAE5", "#86EFAC", fs=7.4)

    _arrow(ax, (2.03, 2.05), (2.72, 2.23), color="#DC2626")
    _arrow(ax, (2.03, 1.73), (2.72, 1.23), color="#D97706")
    _arrow(ax, (4.97, 2.23), (5.55, 2.23), color="#DC2626")
    _arrow(ax, (4.97, 1.23), (5.55, 1.23), color="#D97706")

    ax.text(2.72, 2.52, "Channel A: fact recovery", fontsize=7.2, fontweight="bold", color="#B91C1C")
    ax.text(2.72, 1.52, "Channel B: rule application", fontsize=7.2, fontweight="bold", color="#92400E")
    ax.text(
        4.70,
        0.30,
        "Structure overlap can hide rule failures; procedural accuracy separates the two channels.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#334155",
    )
    save(fig, "failure_channels")


def _panel(ax, xy, w, h, fc) -> None:
    """Draw a subtle diagram panel with a modern card background."""
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.08",
        linewidth=0.8,
        facecolor=fc,
        edgecolor="#E2E8F0",
        zorder=0,
    )
    p.set_path_effects([pe.SimplePatchShadow(offset=(1, -1), alpha=0.10), pe.Normal()])
    ax.add_patch(p)


def _line(ax, p1, p2, color="#475569", lw=1.15) -> None:
    """Draw a clean connector line used by the EER example."""
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=lw, zorder=1)


def _diamond(ax, center, w, h, text, fc, ec):
    """Draw a diamond relationship node in a draw.io-like style."""
    x, y = center
    verts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    p = Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2)
    p.set_path_effects([pe.SimplePatchShadow(offset=(1.2, -1.2), alpha=0.16), pe.Normal()])
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=TEXT_C, fontweight="bold", zorder=3)
    return center


def _pill(ax, xy, w, h, text, ec):
    """Draw a rounded attribute pill and return its center."""
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.18",
        linewidth=1.0,
        facecolor="#FFFFFF",
        edgecolor=ec,
        zorder=2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.3, color=TEXT_C, zorder=3)
    return (x + w / 2, y + h / 2)


def _box(ax, xy, w, h, text, fc, ec="#CBD5E1", fs=7.5, weight="medium"):
    """Draw a rounded box with centered multiline text that stays inside the box."""
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.04",
        linewidth=1.0,
        facecolor=fc,
        edgecolor=ec,
        zorder=2,
    )
    p.set_path_effects([pe.SimplePatchShadow(offset=(1.0, -1.0), alpha=0.12), pe.Normal()])
    ax.add_patch(p)
    lines = text.split("\n")
    line_h = fs * 0.011
    start_y = y + h / 2 + (len(lines) - 1) * line_h / 2
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            start_y - i * line_h,
            line,
            ha="center",
            va="center",
            fontsize=fs,
            color=TEXT_C,
            fontweight=weight,
            zorder=3,
        )
    return (x + w / 2, y + h / 2)


def _badge(ax, xy, text, fc="#FFFFFF", ec="#94A3B8") -> None:
    """Draw a small numbered flow badge for compact step labels."""
    ax.text(
        xy[0],
        xy[1],
        text,
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=TEXT_C,
        bbox=dict(boxstyle="circle,pad=0.22", fc=fc, ec=ec, lw=0.9),
        zorder=5,
    )


def _legend(ax, xy, items) -> None:
    """Draw a compact legend with colored chips."""
    x, y = xy
    _panel(ax, (x, y), 2.25, 0.45 + 0.23 * len(items), "#FFFFFF")
    ax.text(x + 0.14, y + 0.45 + 0.23 * len(items) - 0.16, "Legend", fontsize=7.3, fontweight="bold", color=TEXT_C)
    for i, (label, color) in enumerate(items):
        yy = y + 0.45 + 0.23 * (len(items) - i - 1) - 0.35
        ax.add_patch(FancyBboxPatch((x + 0.14, yy), 0.18, 0.11, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor=color, edgecolor=color, linewidth=0.7, zorder=3))
        ax.text(x + 0.40, yy + 0.055, label, va="center", fontsize=6.9, color="#334155", zorder=3)


def _arrow(ax, p1, p2, color="#475569", label=None):
    """Draw a modern connector, optionally annotated with a step badge."""
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.25,
            color=color,
            shrinkA=2,
            shrinkB=2,
            connectionstyle="arc3,rad=0.0",
        )
    )
    if label:
        _badge(ax, ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.18), label)


def fig_pipeline() -> None:
    """Two-stage FEV pipeline: inventory guard, no gold F1, no icons."""
    fig, ax = plt.subplots(figsize=(11.4, 3.0))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    _panel(ax, (0.10, 0.92), 5.35, 1.95, "#EFF6FF")
    _panel(ax, (5.65, 0.92), 5.55, 1.95, "#ECFDF5")
    ax.plot([5.58, 5.58], [0.98, 2.82], color="#CBD5E1", linewidth=0.9, linestyle=(0, (4, 4)))
    ax.text(0.28, 2.72, "Stage 1: externalize facts", fontsize=9.8, fontweight="bold", color=TECH_C)
    ax.text(5.82, 2.72, "Stage 2: verify and guard", fontsize=9.8, fontweight="bold", color=CASE_C)

    y, h, w = 1.35, 0.88, 1.48
    xs = [0.32, 2.05, 3.78, 5.88, 7.62, 9.36]
    labels = [
        "Requirements",
        "Fact inventory",
        "Draft EER",
        "Rule checker",
        "Refine once",
        "Guard",
    ]
    facecolors = ["#FFFFFF", "#DBEAFE", "#DBEAFE", "#FFFFFF", "#D1FAE5", "#F5F3FF"]
    edges = ["#CBD5E1", "#93C5FD", "#93C5FD", "#BBF7D0", "#86EFAC", "#C4B5FD"]
    for x, lab, fc, ec in zip(xs, labels, facecolors, edges):
        _box(ax, (x, y), w, h, lab, fc, ec, fs=7.2)

    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        _arrow(ax, (x0 + w, y + h / 2), (x1, y + h / 2))
        ax.text((x0 + w + x1) / 2, y + h + 0.06, str(i + 1), ha="center", va="bottom", fontsize=7.0, color="#64748B")

    ax.text(
        5.70,
        0.34,
        "Deployable path: inventory activates checks; guard preserves inventory-supported structure.",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#334155",
    )
    save(fig, "pipeline_verify_refine")


def fig_activation_circularity() -> None:
    """Activation circularity without emoji glyphs or overlapping footer stats."""
    fig, ax = plt.subplots(figsize=(9.8, 2.85))
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 2.85)
    ax.axis("off")

    _panel(ax, (0.08, 0.08), 9.64, 2.70, "#FFFFFF")
    ax.text(4.90, 2.58, "Activation circularity", ha="center", fontsize=11.5, fontweight="bold", color=TEXT_C)
    ax.text(
        4.90,
        2.36,
        "The fact representation also decides which rules verification can see.",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )

    _box(ax, (4.05, 1.95), 1.70, 0.55, "Requirement text", "#F8FAFC", "#94A3B8", fs=8.0)
    _box(ax, (4.05, 1.18), 1.70, 0.55, "Fact inventory", "#DBEAFE", "#3B82F6", fs=8.0, weight="bold")
    _box(ax, (1.55, 0.42), 1.95, 0.55, "Fact representation\n(preserves structure)", "#EFF6FF", "#93C5FD", fs=7.2)
    _box(ax, (6.30, 0.42), 1.70, 0.55, "Rule activation", "#ECFDF5", "#10B981", fs=7.6)
    _box(ax, (6.30, 1.18), 1.70, 0.55, "Checker", "#D1FAE5", "#059669", fs=7.6)
    _box(ax, (3.95, 0.42), 1.90, 0.55, "Guard and refine", "#EDE9FE", "#8B5CF6", fs=7.4)

    _arrow(ax, (4.90, 1.95), (4.90, 1.73), color="#64748B")
    _arrow(ax, (4.05, 1.45), (2.52, 0.97), color="#3B82F6")
    _arrow(ax, (5.75, 1.45), (7.15, 0.97), color="#10B981")
    _arrow(ax, (7.15, 0.97), (7.15, 1.18), color="#10B981")
    _arrow(ax, (6.30, 1.45), (5.85, 0.70), color="#8B5CF6")
    _arrow(ax, (2.52, 0.70), (3.95, 0.70), color="#3B82F6")

    _panel(ax, (0.22, 1.05), 2.55, 0.72, "#FEF2F2")
    ax.text(1.50, 1.55, "Missing cue path", ha="center", fontsize=7.2, fontweight="bold", color="#B91C1C")
    ax.text(1.50, 1.28, "source cue missed -> rule silent", ha="center", fontsize=6.8, color="#991B1B")
    _arrow(ax, (2.77, 1.41), (6.30, 1.41), color="#EF4444")

    _panel(ax, (6.95, 1.05), 2.55, 0.72, "#FFFBEB")
    ax.text(8.22, 1.55, "Hallucinated fact path", ha="center", fontsize=7.2, fontweight="bold", color="#92400E")
    ax.text(8.22, 1.28, "unsupported fact -> wrong rule -> bad repair", ha="center", fontsize=6.8, color="#92400E")
    _arrow(ax, (6.95, 1.41), (6.30, 1.41), color="#F59E0B")

    save(fig, "activation_circularity")


if __name__ == "__main__":
    VLDB.mkdir(parents=True, exist_ok=True)
    fig_case_studies_text_metrics()
    fig_failure_channels()
    fig_pipeline()
    fig_activation_circularity()
