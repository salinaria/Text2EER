"""
Rate-distortion framing for human-like text vs reconstructibility.

Plots (rate=text length / info content, distortion=GED after reconstruction).
Provides per-point scores plus a scalar AUC-style summary for model comparison.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from ..evaluator import graph_edit_distance
from ..facts import fact_precision_recall_f1
from ..ir import EERGraph


def text_rate(text: str) -> Dict[str, float]:
    """Compression-style rate proxies for a generated text."""
    tokens = text.split()
    chars = len(text)
    return {
        "n_chars": float(chars),
        "n_tokens": float(len(tokens)),
        "rate_tokens": float(len(tokens)),
        "rate_chars_log": float(chars),  # raw; log taken at curve level if needed
    }


def score_rate_distortion_point(
    gold: EERGraph,
    reconstructed: EERGraph,
    text: str,
) -> Dict[str, Any]:
    """Single (rate, distortion) point for one text/reconstruction pair."""
    rate = text_rate(text)
    ged = graph_edit_distance(reconstructed, gold)
    facts = fact_precision_recall_f1(reconstructed, gold)
    distortion = ged["ged_normalized"]
    # Efficiency: fidelity per token (higher is better)
    tokens = max(rate["n_tokens"], 1.0)
    efficiency = round(facts.get("f1", 0.0) / (tokens / 100.0), 4)

    return {
        "method": "rate_distortion",
        "rate": rate,
        "distortion": distortion,
        "ged_metrics": ged,
        "reconstruction_f1": facts.get("f1", 0.0),
        "efficiency_f1_per_100tok": efficiency,
        "point": [rate["n_tokens"], distortion],
    }


def pareto_frontier(
    points: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """
    Compute Pareto frontier for minimizing both rate and distortion.

    ``points`` are (rate, distortion); returns sorted non-dominated points.
    """
    sorted_pts = sorted(points, key=lambda p: (p[0], p[1]))
    frontier: List[Tuple[float, float]] = []
    best_d = float("inf")
    for r, d in sorted_pts:
        if d < best_d:
            frontier.append((r, d))
            best_d = d
    return frontier


def summarize_rate_distortion_curve(
    points: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate many per-record points into a curve summary.

    Scalar for comparison: mean efficiency + area proxy under distortion-vs-rate.
    """
    if not points:
        return {"n": 0, "frontier": [], "mean_distortion": 0.0, "mean_rate_tokens": 0.0}

    xy = [(p["rate"]["n_tokens"], p["distortion"]) for p in points]
    frontier = pareto_frontier(xy)
    mean_d = sum(p["distortion"] for p in points) / len(points)
    mean_r = sum(p["rate"]["n_tokens"] for p in points) / len(points)
    mean_eff = sum(p.get("efficiency_f1_per_100tok", 0) for p in points) / len(points)

    # Trapezoid area under frontier (lower is better)
    area = 0.0
    for i in range(1, len(frontier)):
        x0, y0 = frontier[i - 1]
        x1, y1 = frontier[i]
        area += (x1 - x0) * (y0 + y1) / 2.0

    return {
        "n": len(points),
        "frontier": [{"rate_tokens": r, "distortion": d} for r, d in frontier],
        "mean_distortion": round(mean_d, 4),
        "mean_rate_tokens": round(mean_r, 4),
        "mean_efficiency": round(mean_eff, 4),
        "frontier_area": round(area, 4),
        "interpretation": (
            "Prefer lower frontier_area / higher mean_efficiency; "
            "points on frontier dominate others on rate-distortion trade-off"
        ),
    }
