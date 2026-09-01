#!/usr/bin/env python3
"""
Export results charts PDF covering:

  1–2  Soft-parity text metrics (paraphrase-v1)
  3–5  Tech↔human extract (Llama / Gemini / GPT)
  6    Exact vs soft fact match
  7    Paired deltas + reading (tech↔human)
  8    Noise-menu pilot ranking (GPT n=12 × T1–T6)
  9    Noise-menu confirm (GPT n=37) + cross-model
 10    Canonicalization rewrite (raw → rewrite → tech)
 11    Q2 verify-then-refine (scale n=147)
 12    Xlarge-band decomposition

Output: Reports/TECH_VS_HUMAN_CHARTS.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parents[2] / "Reports" / "TECH_VS_HUMAN_CHARTS.pdf"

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

TECH_C = "#2F6FED"
HUMAN_C = "#C47A1A"
RAW_C = "#B45309"
REWRITE_C = "#0F766E"
CTRL_C = "#6B7280"
ACCENT = "#7C3AED"

DATASETS = ["Instructional diagrams", "Web diagrams", "Production schemas", "Synthetic hard"]

TEXT = {
    "soft": {"tech": [0.92, 0.898, 0.881, 0.951], "human": [0.904, 0.909, 0.922, 0.866]},
    "literal": {"tech": [0.791, 0.713, 0.503, 0.718], "human": [0.549, 0.477, 0.24, 0.364]},
    "under": {"tech": [0.169, 0.247, 0.484, 0.413], "human": [0.328, 0.396, 0.683, 0.656]},
    "noise": {"tech": [0.164, 0.216, 0.384, 0.307], "human": [0.3, 0.332, 0.539, 0.49]},
    "words": {"tech": [228.8, 243.1, 257.6, 278.1], "human": [372.2, 372.8, 380.6, 394.1]},
}

LLAMA_CATS = ["Node F1", "Edge F1", "Procedural", "Execution", "Query"]
LLAMA = {
    "overall": {"tech": [0.901, 0.681, 0.391, 0.778, 0.884], "human": [0.659, 0.327, 0.391, 0.656, 0.489]},
    "books": {"tech": [0.917, 0.571, 0.357, 0.714, 0.890], "human": [0.752, 0.367, 0.429, 0.714, 0.699]},
    "internet": {"tech": [0.896, 0.712, 0.400, 0.796, 0.882], "human": [0.633, 0.316, 0.380, 0.640, 0.430]},
}
GEMINI_CATS = LLAMA_CATS
GEMINI = {
    "overall": {"tech": [0.937, 0.742, 0.308, 0.661, 0.900], "human": [0.789, 0.497, 0.308, 0.654, 0.284]},
    "books": {"tech": [0.959, 0.731, 0.400, 0.556, 0.900], "human": [0.924, 0.495, 0.400, 0.600, 0.313]},
    "internet": {"tech": [0.922, 0.748, 0.250, 0.727, 0.901], "human": [0.704, 0.498, 0.250, 0.688, 0.266]},
}
GPT_CATS = LLAMA_CATS
GPT = {
    "overall": {"tech": [0.909, 0.667, 0.351, 0.659, 0.536], "human": [0.707, 0.441, 0.311, 0.621, 0.409]},
    "books": {"tech": [0.954, 0.547, 0.562, 0.582, 0.691], "human": [0.749, 0.381, 0.312, 0.599, 0.486]},
    "internet": {"tech": [0.896, 0.701, 0.293, 0.680, 0.493], "human": [0.695, 0.458, 0.310, 0.627, 0.387]},
}

EXACT_SOFT = {
    "models": ["Llama", "Gemini", "GPT-5.3"],
    "exact_tech": [0.383, 0.527, 0.448],
    "exact_human": [0.176, 0.286, 0.265],
    "soft_tech": [0.582, 0.746, 0.717],
    "soft_human": [0.407, 0.557, 0.568],
}

# Noise-menu pilot GPT n=12 (Δ node, ranked)
PILOT_CONDS = [
    "T2_distrib",
    "T4_vocab",
    "T3_implicit",
    "T1_indirect",
    "T6_all",
    "T5_reorder",
]
PILOT_DELTA_NODE = [-0.245, -0.232, -0.225, -0.223, -0.222, -0.078]
PILOT_SOFT_TEXT = [-0.007, -0.024, -0.007, -0.018, -0.030, -0.017]

# Confirm GPT n=37
CONFIRM_CONDS = ["T2_distribution", "T4_vocab", "T5_reordering"]
CONFIRM_DELTA = [-0.176, -0.172, -0.117]

# Cross-model Δ node
CROSS = {
    "conds": ["T2", "T4", "T5"],
    "GPT pilot": [-0.245, -0.232, -0.078],
    "Gemini": [-0.194, -0.190, -0.092],
    "Llama": [-0.329, -0.262, -0.133],
}

# Canonicalize rewrite
REWRITE_CONDS = [
    "T1_ind",
    "T2_dist",
    "T3_impl",
    "T4_vocab",
    "T5_reord",
    "T6_all",
]
REWRITE_RAW = [0.671, 0.649, 0.670, 0.662, 0.816, 0.672]
REWRITE_REW = [0.965, 0.920, 0.952, 0.941, 0.947, 0.948]
REWRITE_TECH = [0.894, 0.894, 0.894, 0.894, 0.894, 0.894]

# Q2 — primary = scale n=147; prior full114 kept for Spider contrast
Q2 = {
    "scale": {
        "base_proc": 0.548,
        "ref_proc": 0.938,
        "base_node": 0.894,
        "ref_node": 0.899,
        "base_edge": 0.730,
        "ref_edge": 0.726,
        "d_proc": 0.390,
        "d_node": 0.005,
        "d_edge": -0.003,
        "improved": 78,
        "same": 69,
        "worse": 0,
    },
    "by_source": {
        "labels": ["Instructional\nn=48", "Web ½\nn=50", "Synth. hard ¼\nn=49"],
        "base_proc": [0.500, 0.470, 0.673],
        "ref_proc": [0.958, 0.930, 0.925],
        "base_node": [0.880, 0.829, 0.976],
        "ref_node": [0.882, 0.846, 0.970],
    },
    "prior": {
        "labels": ["Half n=57", "Full n=114", "2nd half n=57"],
        "base_proc": [0.588, 0.557, 0.526],
        "ref_proc": [0.921, 0.860, 0.798],
        "base_node": [0.956, 0.963, 0.969],
        "ref_node": [0.956, 0.915, 0.874],
    },
}

# Xlarge
XLARGE = {
    "models": ["Gemini", "Qwen", "GPT"],
    "large_node": [0.813, 0.812, 0.804],
    "xlarge_node": [0.707, 0.718, 0.728],
    "xlarge_hi_node": [1.000, 1.000, 1.000],
    "xlarge_lo_node": [0.677, 0.687, 0.701],
}


def grouped_bars(ax, categories, tech, human, ylabel, title, ylim=None, value_fmt="{:.2f}",
                 labels=("Technical", "Human"), colors=(TECH_C, HUMAN_C)):
    x = np.arange(len(categories))
    w = 0.36
    b1 = ax.bar(x - w / 2, tech, w, label=labels[0], color=colors[0], zorder=3)
    b2 = ax.bar(x + w / 2, human, w, label=labels[1], color=colors[1], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15 if max(len(c) for c in categories) > 10 else 0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold", pad=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, loc="best")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                value_fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#333333",
            )


def triple_bars(ax, categories, a, b, c, ylabel, title, ylim=None,
                labels=("Raw", "Rewrite", "Tech"),
                colors=(RAW_C, REWRITE_C, TECH_C)):
    x = np.arange(len(categories))
    w = 0.25
    bars = []
    for i, (vals, lab, col) in enumerate(zip((a, b, c), labels, colors)):
        br = ax.bar(x + (i - 1) * w, vals, w, label=lab, color=col, zorder=3)
        bars.append(br)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=20)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold", pad=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, loc="best", fontsize=8)
    for br in bars:
        for bar in br:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6,
                color="#333333",
            )


def style_table(table):
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.set_facecolor("#f0f0f0" if r == 0 else "white")
        if r == 0:
            cell.set_text_props(fontweight="bold")


def model_page(pdf, title, subtitle, cats, data, overall_n, books_n, internet_n, source_note):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.915, subtitle, ha="center", fontsize=9, color="#666666")
    ax = fig.add_axes([0.08, 0.52, 0.84, 0.35])
    grouped_bars(ax, cats, data["overall"]["tech"], data["overall"]["human"],
                 "Score (0–1)", f"Overall · n={overall_n}", ylim=(0, 1.08))
    axb = fig.add_axes([0.08, 0.10, 0.40, 0.32])
    axi = fig.add_axes([0.55, 0.10, 0.40, 0.32])
    grouped_bars(axb, cats, data["books"]["tech"], data["books"]["human"],
                 "Score (0–1)", f"Instructional diagrams · n={books_n}", ylim=(0, 1.08))
    grouped_bars(axi, cats, data["internet"]["tech"], data["internet"]["human"],
                 "Score (0–1)", f"Web diagrams · n={internet_n}", ylim=(0, 1.08))
    fig.text(0.08, 0.02, source_note, fontsize=7, color="#888888")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        # ── Cover / index ──────────────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("TTD Results Charts", fontsize=18, fontweight="bold", y=0.94)
        fig.text(
            0.5, 0.88,
            "Tech↔human · noise-menu · rewrite · Q2 scale · xlarge  ·  2026-08-01",
            ha="center", fontsize=10, color="#666666",
        )
        ax = fig.add_axes([0.12, 0.12, 0.76, 0.68])
        ax.axis("off")
        ax.text(
            0, 1.0,
            "CONTENTS\n\n"
            "  1–2   Soft-parity text metrics (paraphrase-v1, n=525)\n"
            "  3–5   Tech↔human extract — Llama / Gemini / GPT-5.3\n"
            "  6     Exact vs soft fact match (same diagrams)\n"
            "  7     Paired deltas & reading (paraphrase-v1)\n"
            "  8     Noise-menu pilot — which transform hurts? (GPT n=12 × T1–T6)\n"
            "  9     Confirm + cross-model — does the ranking hold? (GPT n=37; Llama/Gemini n=12)\n"
            " 10     Canonicalize rewrite — can a general rewrite fix it? (n=12 × 6)\n"
            " 11     Q2 verify-then-refine — scale n=147 (instructional+½web+¼synth. hard)\n"
            " 12     Xlarge decomposition — text vs model on size≥30\n\n"
            "KEY TAKEAWAYS\n"
            "  • Soft text parity ≠ extractability — structure gaps widen under storytelling.\n"
            "  • Four register transforms converge; reordering is the negative control.\n"
            "  • Confirm (n=37): T2≈T4 (−0.176/−0.172); T5 milder (−0.117); cross-model same rank.\n"
            "  • General technical rewrite lifts high-cost transforms +0.27–0.29 node.\n"
            "  • Q2 scale n=147: Δ proc +0.39 · node flat (+0.005) · 0 worse.\n"
            "  • Xlarge collapse is mostly low-text (axis-1 incompleteness).\n",
            va="top", fontsize=11, linespacing=1.5, color="#222222",
            family="DejaVu Sans",
        )
        fig.text(0.12, 0.04, "Source: Complete Report §5.15–5.23 · Reports/*.md", fontsize=8, color="#888888")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 1 — text channel ──────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("1. Technical vs Human Texts", fontsize=16, fontweight="bold", y=0.97)
        fig.text(
            0.5, 0.925,
            "Soft-parity paraphrase-v1 · dual text metrics  ·  n=525",
            ha="center", fontsize=9, color="#666666",
        )
        ax0 = fig.add_axes([0.06, 0.82, 0.88, 0.08])
        ax0.axis("off")
        for i, (lab, val) in enumerate(
            [
                ("Soft recall Δ\n(human − tech)", "−0.017"),
                ("Literal recall Δ", "−0.29"),
                ("Noise θ Δ", "+0.16"),
                ("Structure gap\n(soft ≠ extract)", "wider"),
            ]
        ):
            x0 = i / 4
            ax0.text(x0 + 0.02, 0.7, val, fontsize=14, fontweight="bold", color="#1a1a1a")
            ax0.text(x0 + 0.02, 0.15, lab, fontsize=7, color="#666666", va="top")

        axes = [
            fig.add_axes([0.07, 0.48, 0.40, 0.28]),
            fig.add_axes([0.55, 0.48, 0.40, 0.28]),
            fig.add_axes([0.07, 0.10, 0.40, 0.28]),
            fig.add_axes([0.55, 0.10, 0.40, 0.28]),
        ]
        grouped_bars(axes[0], DATASETS, TEXT["soft"]["tech"], TEXT["soft"]["human"],
                     "Recall (0–1)", "Soft core triple recall (completeness)", ylim=(0, 1.05))
        grouped_bars(axes[1], DATASETS, TEXT["literal"]["tech"], TEXT["literal"]["human"],
                     "Recall (0–1)", "Literal core triple recall (surface)", ylim=(0, 1.05))
        grouped_bars(axes[2], DATASETS, TEXT["under"]["tech"], TEXT["under"]["human"],
                     "Rate (0–1)", "Under-description (literal Gricean)", ylim=(0, 1.05))
        grouped_bars(axes[3], DATASETS, TEXT["noise"]["tech"], TEXT["noise"]["human"],
                     "Noise θ", "Channel noise", ylim=(0, 0.65))
        fig.text(0.06, 0.02, "Source: dual_channel_text_metrics_v2 · paraphrase_of_tech_v1 · soft_parity_ok",
                 fontsize=7, color="#888888")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 2 — words + table ─────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("2. Text-channel differences (continued)", fontsize=14, fontweight="bold", y=0.96)
        ax1 = fig.add_axes([0.07, 0.55, 0.40, 0.32])
        ax2 = fig.add_axes([0.55, 0.55, 0.40, 0.32])
        grouped_bars(ax1, DATASETS, TEXT["words"]["tech"], TEXT["words"]["human"],
                     "Words", "Mean word count", ylim=(0, 500), value_fmt="{:.0f}")
        x = np.arange(len(DATASETS))
        w = 0.36
        ax2.bar(x - w / 2, TEXT["soft"]["human"], w, label="Soft", color="#6B8E23", zorder=3)
        ax2.bar(x + w / 2, TEXT["literal"]["human"], w, label="Literal", color=HUMAN_C, zorder=3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(DATASETS)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Recall (0–1)")
        ax2.set_title("Human: soft vs literal recall", loc="left", fontweight="bold", pad=8)
        ax2.legend(frameon=False, loc="upper right")

        ax_t = fig.add_axes([0.08, 0.12, 0.84, 0.35])
        ax_t.axis("off")
        ax_t.set_title("Text metric summary (paraphrase v1)", loc="left", fontweight="bold", fontsize=11, pad=12)
        table = ax_t.table(
            cellText=[
                ["Instructional diagrams", "48", "0.92", "0.90", "0.79", "0.55", "0.16", "0.30"],
                ["Web diagrams", "100", "0.90", "0.91", "0.71", "0.48", "0.22", "0.33"],
                ["Production schemas", "178", "0.88", "0.92", "0.50", "0.24", "0.38", "0.54"],
                ["Synthetic hard", "199", "0.95", "0.87", "0.72", "0.36", "0.31", "0.49"],
            ],
            colLabels=["Dataset", "n", "Soft tech", "Soft human", "Lit tech", "Lit human", "Noise tech", "Noise human"],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        fig.text(0.08, 0.05,
                 "Soft recall nearly matched (overall Δ −0.017). Soft parity ≠ extractability — see pages 3–7.",
                 fontsize=8, color="#333333")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Pages 3–5 model extracts ───────────────────────────────────
        model_page(pdf, "3. Extract — Llama 3.1 8B (paraphrase-v1)",
                   "Hard instructional+web · n=32 (instructional 7, web 25) · 2 JSON fails excluded",
                   LLAMA_CATS, LLAMA, 32, 7, 25,
                   "Source: tech_vs_human_paraphrase_v1/llama/")
        model_page(pdf, "4. Extract — Gemini Flash (paraphrase-v1)",
                   "Hard ∩ pilot IDs · n=13 (instructional 5, web 8) · small-n caveat",
                   GEMINI_CATS, GEMINI, 13, 5, 8,
                   "Source: tech_vs_human_paraphrase_v1/gemini/")
        model_page(pdf, "5. Extract — GPT-5.3-chat (paraphrase-v1)",
                   "Hard dual-text band · n=37 (instructional 8, web 29)",
                   GPT_CATS, GPT, 37, 8, 29,
                   "Source: tech_vs_human_paraphrase_v1/gpt/")

        # ── Page 6 exact vs soft ───────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("6. Exact vs soft fact match (same diagrams)", fontsize=14, fontweight="bold", y=0.96)
        fig.text(0.5, 0.915,
                 "Gold↔pred fact F1 on identical paired tech/human pipes  ·  soft = semantic label match",
                 ha="center", fontsize=9, color="#666666")
        ax1 = fig.add_axes([0.08, 0.48, 0.40, 0.38])
        ax2 = fig.add_axes([0.55, 0.48, 0.40, 0.38])
        grouped_bars(ax1, EXACT_SOFT["models"], EXACT_SOFT["exact_tech"], EXACT_SOFT["exact_human"],
                     "Fact F1 (0–1)", "Exact fact match", ylim=(0, 1.0))
        grouped_bars(ax2, EXACT_SOFT["models"], EXACT_SOFT["soft_tech"], EXACT_SOFT["soft_human"],
                     "Fact F1 (0–1)", "Soft / semantic fact match", ylim=(0, 1.0))
        ax_t = fig.add_axes([0.08, 0.08, 0.84, 0.32])
        ax_t.axis("off")
        ax_t.set_title("Means + Δ (human − tech)", loc="left", fontweight="bold", fontsize=11, pad=8)
        table = ax_t.table(
            cellText=[
                ["Llama · n=32", "0.383", "0.176", "−0.207", "0.582", "0.407", "−0.176"],
                ["Gemini · n=13", "0.527", "0.286", "−0.241", "0.746", "0.557", "−0.189"],
                ["GPT-5.3 · n=37", "0.448", "0.265", "−0.183", "0.717", "0.568", "−0.149"],
            ],
            colLabels=["Model", "Exact tech", "Exact human", "Δ exact", "Soft tech", "Soft human", "Δ soft"],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        fig.text(0.08, 0.02,
                 "Soft lifts both channels (~+0.20–0.27) but does not erase the tech≻human gap (Δ soft still −0.15 to −0.19).",
                 fontsize=8, color="#333333")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 7 deltas ──────────────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("7. Paired deltas & reading (paraphrase-v1)", fontsize=14, fontweight="bold", y=0.96)
        ax_t = fig.add_axes([0.06, 0.52, 0.88, 0.38])
        ax_t.axis("off")
        ax_t.set_title("Paired deltas (human − technical)", loc="left", fontweight="bold", fontsize=11, pad=8)
        table = ax_t.table(
            cellText=[
                ["Llama · overall", "32", "−0.242", "−0.354", "0.000", "−0.122"],
                ["Llama · instructional", "7", "−0.165", "−0.204", "+0.072", "0.000"],
                ["Llama · web", "25", "−0.263", "−0.396", "−0.020", "−0.156"],
                ["Gemini · overall", "13", "−0.148", "−0.245", "0.000", "−0.007"],
                ["Gemini · instructional", "5", "−0.035", "−0.236", "0.000", "+0.044"],
                ["Gemini · web", "8", "−0.218", "−0.250", "0.000", "−0.039"],
                ["GPT-5.3 · overall", "37", "−0.202", "−0.226", "−0.041", "−0.038"],
                ["GPT-5.3 · instructional", "8", "−0.205", "−0.166", "−0.250", "+0.017"],
                ["GPT-5.3 · web", "29", "−0.201", "−0.243", "+0.017", "−0.053"],
            ],
            colLabels=["Model / dataset", "n", "Δ Node F1", "Δ Edge F1", "Δ Procedural", "Δ Execution"],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.38])
        ax.axis("off")
        ax.text(
            0, 1.0,
            "READING\n"
            "  • Soft text recall matched (Δ −0.017), but structure gaps WIDENED vs pre-v1 — register tax.\n"
            "  • Procedural flat at the mean (Llama/Gemini 0.000; GPT −0.041).\n"
            "  • Exact→soft lifts both; tech still leads under both matchers.\n"
            "  • Q1: structure is text-channel-sensitive; procedural is model-driven.\n\n"
            "NEXT PAGES — mechanism (noise-menu) and fix (canonicalize rewrite).",
            va="top", fontsize=10, linespacing=1.45, color="#222222",
        )
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 8 noise-menu pilot ────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("8. Noise-menu pilot — GPT n=12 × T1–T6", fontsize=14, fontweight="bold", y=0.97)
        fig.text(
            0.08, 0.915,
            "TASK: Apply one register transform at a time to technical text (soft-gated so facts stay recoverable),\n"
            "      then extract with GPT-5.3. Score Δ = noisy condition − same-ID technical extract.\n"
            "NUMBERS: Δ node F1 (left) — how much structure drops. Soft text Δ (right) — completeness still matched (~0).\n"
            "         T1–T4 & T6 ≈ −0.22 to −0.25 node; T5 reordering (control) only −0.078.",
            ha="left", va="top", fontsize=8.5, color="#333333", linespacing=1.35,
        )

        ax1 = fig.add_axes([0.08, 0.42, 0.55, 0.40])
        colors = [CTRL_C if c.startswith("T5") else HUMAN_C for c in PILOT_CONDS]
        bars = ax1.barh(PILOT_CONDS[::-1], PILOT_DELTA_NODE[::-1], color=colors[::-1], zorder=3)
        ax1.axvline(0, color="#999999", lw=0.8)
        ax1.set_xlabel("Δ node F1 (condition − tech)")
        ax1.set_title("Ranking by |Δ node|  ·  more negative = worse extract", loc="left", fontweight="bold", pad=8)
        ax1.set_xlim(-0.32, 0.02)
        for bar, v in zip(bars, PILOT_DELTA_NODE[::-1]):
            ax1.annotate(f"{v:+.3f}", xy=(v, bar.get_y() + bar.get_height() / 2),
                         xytext=(-4, 0), textcoords="offset points",
                         ha="right", va="center", fontsize=8)

        ax2 = fig.add_axes([0.70, 0.42, 0.25, 0.40])
        ax2.barh(PILOT_CONDS[::-1], [abs(x) for x in PILOT_SOFT_TEXT[::-1]], color=TECH_C, zorder=3)
        ax2.set_xlabel("|Soft text Δ|")
        ax2.set_title("Completeness held", loc="left", fontweight="bold", pad=8)
        ax2.set_xlim(0, 0.05)

        ax_t = fig.add_axes([0.08, 0.06, 0.84, 0.30])
        ax_t.axis("off")
        ax_t.set_title("What this means", loc="left", fontweight="bold", fontsize=11, pad=6)
        ax_t.text(
            0, 0.88,
            "Transforms: T1 indirection · T2 distribution · T3 implicitness · T4 vocab · T5 reordering · T6 all-bundle.\n"
            "Four unrelated transforms converge (−0.22 to −0.25) → damage is distance-from-canonical-form, not one trigger.\n"
            "T5 is the negative control (position only; phrasing untouched) and stays cheap. Soft text Δ ≈ 0 rules out omission.\n"
            "→ Fix should be a general technical rewrite (page 10), not four separate detectors.",
            va="top", fontsize=9.5, linespacing=1.45, color="#222222",
        )
        fig.text(0.08, 0.015, "Source: noise_menu_ablation/ · Complete Report §5.21 · NOISE_MENU_ABLATION.md",
                 fontsize=7, color="#888888")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 9 confirm + cross ─────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("9. Noise-menu confirm + cross-model", fontsize=14, fontweight="bold", y=0.97)
        fig.text(
            0.08, 0.915,
            "TASK: Re-check the pilot ranking at scale and across models (same Δ = condition − technical).\n"
            "      Left: GPT-5.3 on full hard cohort n=37 × T2/T4/T5.  Right: Llama + Gemini on pilot n=12.\n"
            "NUMBERS: Confirm T2 −0.176 ≈ T4 −0.172; T5 still mildest (−0.117). Cross-model keeps rank T2 ≳ T4 ≫ T5.",
            ha="left", va="top", fontsize=8.5, color="#333333", linespacing=1.35,
        )

        ax1 = fig.add_axes([0.08, 0.48, 0.40, 0.34])
        cols = [HUMAN_C, HUMAN_C, CTRL_C]
        bars = ax1.bar(CONFIRM_CONDS, CONFIRM_DELTA, color=cols, zorder=3)
        ax1.axhline(0, color="#999999", lw=0.8)
        ax1.set_ylabel("Δ node F1")
        ax1.set_title("Confirm — GPT n=37  ·  does T2≈T4 survive?", loc="left", fontweight="bold", pad=8)
        ax1.set_ylim(-0.25, 0.02)
        for bar, v in zip(bars, CONFIRM_DELTA):
            ax1.annotate(f"{v:+.3f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                         xytext=(0, -10), textcoords="offset points",
                         ha="center", va="top", fontsize=9, fontweight="bold")

        ax2 = fig.add_axes([0.55, 0.48, 0.40, 0.34])
        x = np.arange(3)
        w = 0.25
        for i, (name, col) in enumerate(
            [("GPT pilot", TECH_C), ("Gemini", ACCENT), ("Llama", HUMAN_C)]
        ):
            ax2.bar(x + (i - 1) * w, CROSS[name], w, label=name, color=col, zorder=3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(CROSS["conds"])
        ax2.axhline(0, color="#999999", lw=0.8)
        ax2.set_ylabel("Δ node F1")
        ax2.set_title("Cross-model · pilot n=12  ·  same rank?", loc="left", fontweight="bold", pad=8)
        ax2.set_ylim(-0.40, 0.02)
        ax2.legend(frameon=False, fontsize=8)

        ax_t = fig.add_axes([0.08, 0.06, 0.84, 0.35])
        ax_t.axis("off")
        ax_t.set_title("Key numbers", loc="left", fontweight="bold", fontsize=11, pad=6)
        table = ax_t.table(
            cellText=[
                ["GPT confirm n=37", "−0.176", "−0.172", "−0.117", "T2≈T4; T5 mildest — pattern holds"],
                ["GPT pilot n=12", "−0.245", "−0.232", "−0.078", "pilot magnitudes (smaller n)"],
                ["Gemini n=12", "−0.194", "−0.190", "−0.092", "T2≈T4 replicated"],
                ["Llama n=12", "−0.329", "−0.262", "−0.133", "same rank; larger absolute tax"],
            ],
            colLabels=["Run", "T2 Δ node", "T4 Δ node", "T5 Δ node", "Takeaway"],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        fig.text(0.08, 0.015,
                 "Source: noise_menu_ablation/confirm_gpt37/ · cross_{gemini,llama}12/ · §5.21",
                 fontsize=7, color="#888888")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 10 canonicalize rewrite ───────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("10. Canonicalization rewrite — register-tax fix", fontsize=14, fontweight="bold", y=0.97)
        fig.text(
            0.08, 0.915,
            "TASK: Fix for the register tax — rewrite noisy text into canonical technical prose (vocab + connectors +\n"
            "      sentence–fact binding), then extract with GPT-5.3. Compare three arms on the same IDs.\n"
            "NUMBERS: Bars = node F1. Raw ≈ 0.65–0.67 on high-cost transforms; Rewrite ≈ 0.92–0.97; Tech = 0.894.\n"
            "         Δ(rew−raw) +0.27 to +0.29 on T1–T4/T6; T5 control gets smaller lift (+0.131).",
            ha="left", va="top", fontsize=8.5, color="#333333", linespacing=1.35,
        )

        ax1 = fig.add_axes([0.08, 0.44, 0.84, 0.38])
        triple_bars(ax1, REWRITE_CONDS, REWRITE_RAW, REWRITE_REW, REWRITE_TECH,
                    "Node F1 (0–1)", "Three arms: Raw noisy → Rewrite → Technical baseline", ylim=(0, 1.08))

        ax_t = fig.add_axes([0.08, 0.05, 0.84, 0.32])
        ax_t.axis("off")
        ax_t.set_title("Per-condition node F1  ·  Δ(rew−raw) = recovery from register tax",
                       loc="left", fontweight="bold", fontsize=11, pad=6)
        table = ax_t.table(
            cellText=[
                ["T1_indirection", "0.671", "0.965", "0.894", "+0.294", "+0.071"],
                ["T2_distribution", "0.649", "0.920", "0.894", "+0.271", "+0.026"],
                ["T3_implicitness", "0.670", "0.952", "0.894", "+0.283", "+0.058"],
                ["T4_vocab", "0.662", "0.941", "0.894", "+0.279", "+0.047"],
                ["T5_reordering", "0.816", "0.947", "0.894", "+0.131", "+0.052"],
                ["T6_all", "0.672", "0.948", "0.894", "+0.276", "+0.054"],
            ],
            colLabels=["Condition", "Raw", "Rewrite", "Tech", "Δ(rew−raw)", "Δ(rew−tech)"],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        fig.text(0.08, 0.01,
                 "One general rewrite recovers all high-cost transforms. Source: canonicalize_rewrite/noise_pilot_gpt12/ · §5.23",
                 fontsize=7, color="#888888")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 11 Q2 ─────────────────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("11. Q2 verify-then-refine — Gemini scale n=147", fontsize=14, fontweight="bold", y=0.97)
        s = Q2["scale"]
        fig.text(
            0.08, 0.915,
            "TASK: Can prompting fix model-side Diagramnesia?\n"
            "      Cohort = all instructional + ½ web + ¼ synthetic hard (seed 42) → verify procedural rules → refine.\n"
            f"NUMBERS (scale n=147): procedural {s['base_proc']:.3f}→{s['ref_proc']:.3f} (Δ +{s['d_proc']:.3f}) · "
            f"node {s['base_node']:.3f}→{s['ref_node']:.3f} (Δ +{s['d_node']:.3f}) · "
            f"edge {s['base_edge']:.3f}→{s['ref_edge']:.3f} (Δ {s['d_edge']:+.3f}) · "
            f"↑/=/↓ = {s['improved']}/{s['same']}/{s['worse']}.",
            ha="left", va="top", fontsize=8.5, color="#333333", linespacing=1.35,
        )

        ax0 = fig.add_axes([0.08, 0.52, 0.50, 0.32])
        grouped_bars(
            ax0,
            ["Node F1", "Edge F1", "Procedural"],
            [s["base_node"], s["base_edge"], s["base_proc"]],
            [s["ref_node"], s["ref_edge"], s["ref_proc"]],
            "Score (0–1)",
            "Overall — scale n=147 (baseline vs refined)",
            ylim=(0, 1.08),
            labels=("Baseline", "Refined"),
            colors=(CTRL_C, REWRITE_C),
        )

        ax_d = fig.add_axes([0.64, 0.52, 0.30, 0.32])
        ax_d.axis("off")
        ax_d.set_title("Scale n=147 deltas", loc="left", fontweight="bold", fontsize=11, pad=4)
        ax_d.text(
            0, 0.85,
            "Primary DV (want ↑)\n"
            f"  Procedural  +{s['d_proc']:.3f}\n\n"
            "Guardrails (want flat)\n"
            f"  Node F1     +{s['d_node']:.3f}\n"
            f"  Edge F1     {s['d_edge']:+.3f}\n\n"
            f"Improved / same / worse\n"
            f"  {s['improved']} / {s['same']} / {s['worse']}\n\n"
            "Prior full114 (Spider):\n"
            "  Proc +0.303 · Node −0.047",
            va="top", fontsize=9.5, linespacing=1.4, color="#222222",
            family="DejaVu Sans",
        )

        bs = Q2["by_source"]
        ax1 = fig.add_axes([0.08, 0.28, 0.40, 0.18])
        grouped_bars(
            ax1, bs["labels"],
            bs["base_proc"], bs["ref_proc"],
            "Proc", "By source — procedural",
            ylim=(0, 1.08),
            labels=("Baseline", "Refined"),
            colors=(CTRL_C, REWRITE_C),
        )
        ax1.legend(frameon=False, fontsize=7, loc="lower right")

        ax2 = fig.add_axes([0.55, 0.28, 0.40, 0.18])
        grouped_bars(
            ax2, bs["labels"],
            bs["base_node"], bs["ref_node"],
            "Node", "By source — node F1 (guardrail)",
            ylim=(0.75, 1.05),
            labels=("Baseline", "Refined"),
            colors=(CTRL_C, RAW_C),
        )
        ax2.legend(frameon=False, fontsize=7, loc="lower right")

        ax_t = fig.add_axes([0.08, 0.02, 0.84, 0.22])
        ax_t.axis("off")
        ax_t.set_title("Scale vs prior high-text slices", loc="left", fontweight="bold", fontsize=10, pad=4)
        table = ax_t.table(
            cellText=[
                ["Scale n=147", "0.548→0.938", "+0.390", "0.894→0.899", "+0.005", "0.730→0.726", "−0.003"],
                ["Instructional n=48", "0.500→0.958", "+0.458", "0.880→0.882", "+0.002", "—", "—"],
                ["Web ½ n=50", "0.470→0.930", "+0.460", "0.829→0.846", "+0.017", "—", "—"],
                ["Synth. hard ¼ n=49", "0.673→0.925", "+0.252", "0.976→0.970", "−0.006", "—", "—"],
                ["Prior full114", "0.557→0.860", "+0.303", "0.963→0.915", "−0.047", "0.795→0.709", "−0.085"],
            ],
            colLabels=[
                "Slice", "Procedural", "Δ proc", "Node F1", "Δ node", "Edge F1", "Δ edge",
            ],
            loc="upper center", cellLoc="center",
        )
        style_table(table)
        fig.text(
            0.08, 0.005,
            "Scale cohort: procedural ↑ with structure flat. Prior full114 node slip is Spider-driven. "
            "Source: q2_verify_refine/…/annotation_scale_147/ · §5.15",
            fontsize=7, color="#888888",
        )
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Page 12 xlarge ─────────────────────────────────────────────
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("12. Xlarge-band decomposition", fontsize=14, fontweight="bold", y=0.96)
        fig.text(0.5, 0.915,
                 "Offline ×326 · xlarge = size ≥ 30 · high-text = core_triple_recall ≥ 0.85",
                 ha="center", fontsize=9, color="#666666")

        ax1 = fig.add_axes([0.08, 0.48, 0.84, 0.38])
        x = np.arange(3)
        w = 0.2
        series = [
            ("large", XLARGE["large_node"], TECH_C),
            ("xlarge", XLARGE["xlarge_node"], HUMAN_C),
            ("xlarge∩high-text", XLARGE["xlarge_hi_node"], REWRITE_C),
            ("xlarge∩low-text", XLARGE["xlarge_lo_node"], RAW_C),
        ]
        for i, (lab, vals, col) in enumerate(series):
            ax1.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col, zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(XLARGE["models"])
        ax1.set_ylabel("Node F1")
        ax1.set_title("Node F1 by band × text quality", loc="left", fontweight="bold", pad=8)
        ax1.set_ylim(0, 1.08)
        ax1.legend(frameon=False, ncol=2, fontsize=8)

        ax_t = fig.add_axes([0.08, 0.08, 0.84, 0.32])
        ax_t.axis("off")
        ax_t.set_title("Reading", loc="left", fontweight="bold", fontsize=11, pad=8)
        ax_t.text(
            0, 0.9,
            "~10/11 xlarge IDs are low-text. The single high-text xlarge recovers to node F1 = 1.0\n"
            "on Gemini, Qwen, and GPT — above large-band means. Primary driver of the reported\n"
            "xlarge stress band is text incompleteness (Q1 axis 1), not a unique size≥30 model failure.\n"
            "Caveat: n_high-text = 1. Prefer completeness interventions on large schemas first.\n\n"
            "Source: xlarge_decomposition/ · Complete Report §5.22 · XLARGE_DECOMPOSITION.md",
            va="top", fontsize=10, linespacing=1.45, color="#222222",
        )
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

    print(f"[ok] wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
