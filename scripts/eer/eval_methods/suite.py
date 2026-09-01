"""
Unified orchestrator for all catalogued evaluation methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..evaluator import graph_edit_distance
from ..facts import fact_precision_recall_f1
from ..ir import EERGraph
from .cycle_consistency import score_cycle_consistency
from .declarative_procedural import score_declarative_procedural
from .decomposed import score_decomposed
from .decoupled import score_decoupled
from .downstream_queries import score_downstream_queries
from .execution_match import score_execution_match
from .gricean import score_gricean
from .llm_judge import score_llm_judge
from .nli_text_quality import score_nli_text_quality
from .rate_distortion import score_rate_distortion_point
from .self_consistency import score_self_consistency
from .signaling_game import score_signaling_game
from .triple_extraction import score_triple_extraction
from .whitelist import count_whitelisted_additions


@dataclass
class EvalContext:
    """Inputs available for scoring one record."""

    gold: EERGraph
    text: str
    predicted: Optional[EERGraph] = None
    """Primary text→diagram prediction (pipeline output)."""
    reconstructions: List[EERGraph] = field(default_factory=list)
    """Extra samples for self-consistency (may include ``predicted``)."""
    use_llm: bool = False
    use_nli: bool = True
    model: Optional[str] = None
    declarative_cache: Optional[Dict[str, Any]] = None


def _need_pred(ctx: EvalContext) -> EERGraph:
    if ctx.predicted is None:
        raise ValueError("predicted graph required for this method")
    return ctx.predicted


def _recon_or_pred(ctx: EvalContext) -> EERGraph:
    if ctx.predicted is not None:
        return ctx.predicted
    if ctx.reconstructions:
        return ctx.reconstructions[0]
    raise ValueError("need predicted or reconstructions")


def _run_ged_smatch(ctx: EvalContext) -> Dict[str, Any]:
    pred = _need_pred(ctx)
    ged = graph_edit_distance(pred, ctx.gold)
    facts = fact_precision_recall_f1(pred, ctx.gold)
    return {
        "method": "ged_smatch",
        "ged_metrics": ged,
        "fact_metrics": facts,
        "note": "GED over structural tuples; fact F1 as SMATCH-style overlap proxy",
    }


def _run_whitelist(ctx: EvalContext) -> Dict[str, Any]:
    pred = _need_pred(ctx)
    return {
        "method": "whitelist",
        **count_whitelisted_additions(pred, ctx.gold),
    }


def _run_prediction_fidelity(ctx: EvalContext) -> Dict[str, Any]:
    """Pred-vs-gold structural fidelity (formerly misused as suite cycle)."""
    pred = _need_pred(ctx)
    out = score_cycle_consistency(ctx.gold, pred, ctx.text)
    out["method"] = "prediction_fidelity"
    out["note"] = (
        "Compares extractor prediction to gold (not an independent text round-trip). "
        "Use cycle_consistency with ctx.reconstructions from an independent reconstructor."
    )
    return out


def _run_cycle_consistency(ctx: EvalContext) -> Dict[str, Any]:
    """
    True Challenge-1 cycle: independent reconstruction from text vs gold.

    Requires ctx.reconstructions populated by an extractor that is NOT the
    condition under test (Confound A). Does not silently fall back to predicted.
    """
    if not ctx.reconstructions:
        return {
            "method": "cycle_consistency",
            "skipped": True,
            "error": (
                "true cycle_consistency requires ctx.reconstructions from an "
                "independent reconstructor; prediction-only fallback removed "
                "(see prediction_fidelity)"
            ),
            "cycle_score": None,
        }
    recon = ctx.reconstructions[0]
    out = score_cycle_consistency(ctx.gold, recon, ctx.text)
    out["n_reconstructions"] = len(ctx.reconstructions)
    return out


METHOD_REGISTRY: Dict[str, Callable[[EvalContext], Dict[str, Any]]] = {
    # Challenge 1 — text quality
    "cycle_consistency": _run_cycle_consistency,
    "prediction_fidelity": _run_prediction_fidelity,
    "triple_extraction": lambda ctx: score_triple_extraction(ctx.gold, ctx.text),
    "nli_text_quality": lambda ctx: score_nli_text_quality(
        ctx.gold, ctx.text, use_nli=ctx.use_nli
    ),
    "gricean_quantity": lambda ctx: score_gricean(ctx.gold, ctx.text),
    # Challenge 2 — diagram quality
    "execution_match": lambda ctx: score_execution_match(_need_pred(ctx)),
    "ged_smatch": _run_ged_smatch,
    "decomposed_scoring": lambda ctx: score_decomposed(_need_pred(ctx), ctx.gold),
    "whitelist": _run_whitelist,
    "decoupled_metrics": lambda ctx: score_decoupled(
        _need_pred(ctx), ctx.gold, source_text=ctx.text
    ),
    "llm_judge": lambda ctx: score_llm_judge(
        _need_pred(ctx), ctx.gold, ctx.text, use_llm=ctx.use_llm, model=ctx.model
    ),
    "downstream_queries": lambda ctx: score_downstream_queries(
        _need_pred(ctx), ctx.gold
    ),
    # Novelty / framing (supplementary diagnostics — use true recon when provided)
    "rate_distortion": lambda ctx: score_rate_distortion_point(
        ctx.gold,
        (ctx.reconstructions[0] if ctx.reconstructions else _need_pred(ctx)),
        ctx.text,
    ),
    "self_consistency": lambda ctx: score_self_consistency(
        ctx.gold,
        ctx.reconstructions or ([ctx.predicted] if ctx.predicted else []),
        ctx.text,
    ),
    "declarative_procedural": lambda ctx: score_declarative_procedural(
        _need_pred(ctx),
        ctx.gold,
        use_llm=ctx.use_llm,
        model=ctx.model,
        declarative_cache=ctx.declarative_cache,
    ),
    "signaling_game": lambda ctx: score_signaling_game(
        ctx.gold,
        (ctx.reconstructions[0] if ctx.reconstructions else _need_pred(ctx)),
        ctx.text,
    ),
}


# Prioritized order for experiments
DEFAULT_METHODS: List[str] = [
    "whitelist",
    "decomposed_scoring",
    "decoupled_metrics",
    "execution_match",
    "ged_smatch",
    "downstream_queries",
    "prediction_fidelity",
    "cycle_consistency",
    "triple_extraction",
    "nli_text_quality",
    "gricean_quantity",
    "rate_distortion",
    "self_consistency",
    "declarative_procedural",
    "llm_judge",
    "signaling_game",
]


def run_method(name: str, ctx: EvalContext) -> Dict[str, Any]:
    """Run a single named method; returns error dict on failure."""
    if name not in METHOD_REGISTRY:
        return {"method": name, "error": f"unknown method: {name}"}
    try:
        return METHOD_REGISTRY[name](ctx)
    except Exception as exc:
        return {"method": name, "error": str(exc)[:300]}


def run_all_methods(
    ctx: EvalContext,
    methods: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run selected (or all default) methods and return a keyed report."""
    selected = list(methods) if methods else list(DEFAULT_METHODS)
    report: Dict[str, Any] = {}
    for name in selected:
        report[name] = run_method(name, ctx)
    return report


def aggregate_method_reports(
    per_record: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate scalar fields across records for each method.

    Collects numeric leaves one level deep (and a few known nested keys).
    """
    from .rate_distortion import summarize_rate_distortion_curve

    summary: Dict[str, Any] = {"n_records": len(per_record), "methods": {}}

    # Gather method keys
    method_names: List[str] = []
    for row in per_record:
        for k in row.get("methods", {}):
            if k not in method_names:
                method_names.append(k)

    for name in method_names:
        scalars: Dict[str, List[float]] = {}
        errors = 0
        rd_points = []
        for row in per_record:
            m = row.get("methods", {}).get(name)
            if not m:
                continue
            if m.get("error"):
                errors += 1
                continue
            if name == "rate_distortion" and "rate" in m:
                rd_points.append(m)
            for key, val in m.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    scalars.setdefault(key, []).append(float(val))
                elif isinstance(val, dict):
                    for k2, v2 in val.items():
                        if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                            scalars.setdefault(f"{key}.{k2}", []).append(float(v2))

        means = {
            k: round(sum(vs) / len(vs), 4) for k, vs in scalars.items() if vs
        }
        entry: Dict[str, Any] = {"means": means, "n_errors": errors}
        if name == "rate_distortion" and rd_points:
            entry["curve"] = summarize_rate_distortion_curve(rd_points)
        summary["methods"][name] = entry

    return summary
