#!/usr/bin/env python3
"""Multi-model verification-ceiling and family-delta figures. No LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "VLDB27" / "figures"
TABLES = ROOT / "Research" / "Experiments" / "eval_methods" / "reviewer_followup" / "all_model_result_tables"
GUARD = ROOT / "Research" / "Experiments" / "eval_methods" / "reviewer_followup" / "goldfree_guard"

FAMILY_LABELS = {
    "pk_required": "PK",
    "mn_junction": "M:N",
    "weak_identifying": "Weak ID",
    "nary_rel": "N-ary",
}
MODEL_ORDER = ["GPT-5.5", "Qwen", "Llama", "Gemini", "Claude", "Gemma"]
MODEL_COLORS = ["#4C78A8", "#54A24B", "#72B7B2", "#F58518", "#E45756", "#B279A2"]


def _load_summary() -> Dict[str, Any]:
    return json.loads((TABLES / "summary.json").read_text(encoding="utf-8"))


def _pin_procedural() -> Dict[str, Dict[str, float]]:
    """Deployable headline RC for verification-ceiling bars."""
    summary = _load_summary()
    guard = json.loads((GUARD / "summary.json").read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    gpt_direct = float(guard["means"]["A"]["procedural"])
    gpt_fev = float(guard["means"]["guard_inventory"]["procedural"])
    gpt_ext = float(guard["means"]["F"]["procedural"])
    gpt_ung = float(guard["means"]["F_Q2_raw"]["procedural"])
    out["GPT-5.5"] = {
        "Direct": round(gpt_direct, 3),
        "Ext.": round(gpt_ext, 3),
        "Unguarded": round(gpt_ung, 3),
        "FEV": round(gpt_fev, 3),
    }
    for model in MODEL_ORDER[1:]:
        fam = summary[model]["families"]
        # Macro over the four active pin families is not headline RC; use stack means when present.
        stack_name = summary[model]["source"]
        pilot = ROOT / "Research" / "Experiments" / "eval_methods" / "fact_preserving_pilot" / stack_name
        if pilot.exists() and (pilot / "summary.json").exists():
            s = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
            direct = float(s["means"]["A"]["procedural"])
            ext = float(s["means"]["F"]["procedural"])
            fev = float(s["means"]["F_Q2"]["procedural"])
            raw = s["means"].get("F_Q2_raw", s["means"]["F_Q2"])
            ung = float(raw["procedural"])
        else:
            direct = ext = fev = ung = 0.0
        out[model] = {
            "Direct": round(direct, 3),
            "Ext.": round(ext, 3),
            "Unguarded": round(ung, 3),
            "FEV": round(fev, 3),
        }
    return out


def _family_pairs(summary: Dict[str, Any]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Direct vs deployable FEV family accuracy per backbone."""
    out: Dict[str, Dict[str, Tuple[float, float]]] = {label: {} for label in FAMILY_LABELS.values()}
    key_map = {v: k for k, v in FAMILY_LABELS.items()}
    for model in MODEL_ORDER:
        fams = summary[model]["families"]
        for label, rule in key_map.items():
            block = fams.get(rule) or {}
            a, fq = block.get("A"), block.get("F_Q2")
            if a is not None and fq is not None:
                out[label][model] = (float(a), float(fq))
    return out


# Camera-ready typography for in-paper result plots.
AXIS_FONT = 13
TICK_FONT = 12
LEGEND_FONT = 13


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": AXIS_FONT,
            "axes.titlesize": AXIS_FONT,
            "axes.labelsize": AXIS_FONT,
            "xtick.labelsize": TICK_FONT,
            "ytick.labelsize": TICK_FONT,
            "legend.fontsize": LEGEND_FONT,
            "figure.dpi": 200,
        }
    )


def _clean_spines(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def ceiling_figure(ceiling: Dict[str, Dict[str, float]]) -> None:
    _style()
    models = MODEL_ORDER
    arms = ["Direct", "Ext.", "Unguarded", "FEV"]
    x = np.arange(len(models))
    width = 0.18
    colors = ["#4C78A8", "#54A24B", "#F58518", "#E45756"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for i, (arm, color) in enumerate(zip(arms, colors)):
        ys = [ceiling[m][arm] for m in models]
        ax.bar(x + (i - 1.5) * width, ys, width, label=arm, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("EER-RC")
    ax.set_ylim(0.0, 1.0)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _clean_spines(ax)
    fig.subplots_adjust(bottom=0.24)
    fig.tight_layout()
    fig.savefig(FIG / "verification_ceiling.pdf")
    fig.savefig(FIG / "verification_ceiling.png")
    plt.close(fig)


# Published-pin values from tab:four_stage (headline EER-RC, per-record mean).
STAGE_RC: Dict[str, List[float]] = {
    "GPT-5.5": [0.536, 0.674, 0.765, 0.702],
    "Qwen": [0.369, 0.593, 0.631, 0.611],
    "Llama": [0.511, 0.558, 0.571, 0.583],
    "Gemini": [0.391, 0.411, 0.672, 0.432],
    "Claude": [0.516, 0.432, 0.750, 0.698],
    "Gemma": [0.385, 0.312, 0.625, 0.438],
}
STAGE_LABELS = ["Baseline", "Fact-Ext.", "Unguarded", "FEV"]

# Published-pin inventory-guard outcome rates from tab:guard_2x2 (percent).
GUARD_OUTCOMES: Dict[str, Dict[str, float | None]] = {
    "GPT-5.5": {"acc_ben": 40.0, "rej_ben": 60.0, "acc_harm": 13.3, "rej_harm": 86.7},
    "Qwen": {"acc_ben": 52.9, "rej_ben": 47.1, "acc_harm": 33.3, "rej_harm": 66.7},
    "Llama": {"acc_ben": 46.2, "rej_ben": 53.8, "acc_harm": 62.5, "rej_harm": 37.5},
    "Gemini": {"acc_ben": 14.3, "rej_ben": 85.7, "acc_harm": 0.0, "rej_harm": 100.0},
    "Claude": {"acc_ben": 12.5, "rej_ben": 87.5, "acc_harm": None, "rej_harm": None},
    "Gemma": {"acc_ben": 9.7, "rej_ben": 90.3, "acc_harm": 50.0, "rej_harm": 50.0},
}


def stage_decomposition_figure() -> None:
    """Connected stage plot for four-stage EER-RC decomposition (tab:four_stage)."""
    _style()
    x = np.arange(len(STAGE_LABELS))
    fig, ax = plt.subplots(figsize=(7.4, 3.35))
    for model, color in zip(MODEL_ORDER, MODEL_COLORS):
        ys = STAGE_RC[model]
        ax.plot(x, ys, marker="o", markersize=7.0, linewidth=2.2, label=model, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_LABELS)
    ax.set_ylabel("EER-RC")
    ax.set_ylim(0.25, 0.82)
    ax.legend(
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        columnspacing=1.0,
        handletextpad=0.45,
    )
    _clean_spines(ax)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(FIG / "four_stage_decomposition.pdf", bbox_inches="tight")
    fig.savefig(FIG / "four_stage_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def guard_outcomes_figure() -> None:
    """100% stacked bars for inventory-guard outcome rates (tab:guard_2x2)."""
    _style()
    models = MODEL_ORDER
    group_step = 3.0
    pair_gap = 0.55
    bar_w = 0.78
    x_groups = np.arange(len(models)) * group_step
    ben_colors = ("#54A24B", "#CBD5E1")  # accepted beneficial, rejected beneficial
    harm_colors = ("#E45756", "#4C78A8")  # accepted harmful, rejected harmful

    fig, ax = plt.subplots(figsize=(8.2, 3.65))
    for i, model in enumerate(models):
        cx = x_groups[i]
        lx = cx - pair_gap / 2
        rx = cx + pair_gap / 2
        row = GUARD_OUTCOMES[model]
        ax.bar(
            lx,
            row["acc_ben"],
            bar_w,
            color=ben_colors[0],
            edgecolor="white",
            linewidth=0.6,
        )
        ax.bar(
            lx,
            row["rej_ben"],
            bar_w,
            bottom=row["acc_ben"],
            color=ben_colors[1],
            edgecolor="white",
            linewidth=0.6,
        )
        if row["acc_harm"] is not None:
            ax.bar(
                rx,
                row["acc_harm"],
                bar_w,
                color=harm_colors[0],
                edgecolor="white",
                linewidth=0.6,
            )
            ax.bar(
                rx,
                row["rej_harm"],
                bar_w,
                bottom=row["acc_harm"],
                color=harm_colors[1],
                edgecolor="white",
                linewidth=0.6,
            )

    ax.set_xticks(x_groups)
    ax.set_xticklabels(models)
    ax.set_xlim(x_groups[0] - 1.35, x_groups[-1] + 1.35)
    ax.set_ylabel("Share of edit episodes (%)")
    ax.set_ylim(0, 100)
    from matplotlib.patches import Patch

    legend_items = [
        Patch(facecolor=ben_colors[0], label="Accepted beneficial"),
        Patch(facecolor=ben_colors[1], label="Rejected beneficial"),
        Patch(facecolor=harm_colors[0], label="Accepted harmful"),
        Patch(facecolor=harm_colors[1], label="Rejected harmful"),
    ]
    legend = ax.legend(
        handles=legend_items,
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        columnspacing=1.1,
        handletextpad=0.55,
        handlelength=1.4,
        fontsize=LEGEND_FONT,
    )
    ax.text(
        0.5,
        1.03,
        "Paired bars: left = beneficial-edit episodes, right = harmful-edit episodes",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=TICK_FONT,
        color="#475569",
        clip_on=False,
    )
    _clean_spines(ax)
    fig.subplots_adjust(top=0.90, bottom=0.26)
    fig.savefig(FIG / "guard_outcomes.pdf", bbox_inches="tight")
    fig.savefig(FIG / "guard_outcomes.png", bbox_inches="tight")
    plt.close(fig)


def family_delta_figure(family: Dict[str, Dict[str, Tuple[float, float]]]) -> None:
    _style()
    families: List[str] = list(FAMILY_LABELS.values())
    models = MODEL_ORDER
    x = np.arange(len(families))
    width = 0.12
    fig, ax = plt.subplots(figsize=(8.2, 3.85))
    all_deltas: List[float] = []
    for i, (model, color) in enumerate(zip(models, MODEL_COLORS)):
        deltas = []
        for fam in families:
            pair = family[fam].get(model)
            deltas.append(pair[1] - pair[0] if pair else 0.0)
        all_deltas.extend(deltas)
        ax.bar(x + (i - 2.5) * width, deltas, width, label=model, color=color)
    ax.axhline(0.0, color="0.4", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_ylabel(r"$\Delta$ family accuracy (FEV $-$ Baseline)")
    ymin = min(min(all_deltas) - 0.06, -0.30)
    ymax = max(max(all_deltas) + 0.06, 0.45)
    ax.set_ylim(ymin, ymax)
    ax.legend(
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        columnspacing=1.4,
        handletextpad=0.65,
        handlelength=1.8,
        fontsize=14,
        markerscale=1.3,
    )
    _clean_spines(ax)
    fig.subplots_adjust(bottom=0.32)
    fig.savefig(FIG / "eer_family_delta.pdf", bbox_inches="tight")
    fig.savefig(FIG / "eer_family_delta.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    import run_all_model_result_tables as art  # noqa: WPS433

    art.main()
    summary = _load_summary()
    ceiling = _pin_procedural()
    family = _family_pairs(summary)
    ceiling_figure(ceiling)
    family_delta_figure(family)
    stage_decomposition_figure()
    guard_outcomes_figure()
    print("figure source: published pin (full 54 for GPT/Qwen/Llama; cs16 cohort for Gemini/Claude/Gemma)")
    print(
        f"wrote {FIG / 'verification_ceiling.pdf'}, {FIG / 'eer_family_delta.pdf'}, "
        f"{FIG / 'four_stage_decomposition.pdf'}, {FIG / 'guard_outcomes.pdf'}"
    )


if __name__ == "__main__":
    main()
