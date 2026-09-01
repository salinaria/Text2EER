"""
Evaluation suite for Text-to-EERD predictions.

Metrics (all falsifiable, vs. gold IR):
  - Fact-level precision / recall / F1 (per fact type)
  - Graph edit distance (structural)
  - Constraint satisfaction rate (validator error codes)
  - DDL compilability (% that compile to loadable relational schema)
  - Human-style score (corpus label distance proxy)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .canonicalize import LabelCanonicalizer
from .facts import extract_facts, fact_precision_recall_f1, faithfulness_against_text
from .ir import BinaryRelationship, EERGraph, ISARelationship, from_dict
from .validator import validate_eer


def _norm_label(s: str) -> str:
    """Normalize labels so case / underscore / spacing do not inflate GED."""
    import re

    return re.sub(r"[_\- .]", "", s.lower())


def _structural_tuple(graph: EERGraph, *, normalize_labels: bool = False) -> Set[Tuple]:
    """Flatten graph to a set of structural tuples for edit distance."""
    norm = _norm_label if normalize_labels else (lambda s: s)

    def _norm_card(c: str) -> str:
        c = c.strip().lower()
        # Collapse common synonyms so GED is not casing/wording noise
        if c in ("1", "one", "exactly one", "at most one"):
            return "1"
        if c in ("n", "m", "many", "multiple", "*"):
            return "n"
        return c

    items: Set[Tuple] = set()
    for name, ent in graph.entities.items():
        items.add(
            (
                "E",
                norm(name),
                ent.weak,
                tuple(sorted(norm(pk) for pk in ent.primary_keys)),
            )
        )
        for a in ent.attributes:
            items.add(("A", norm(name), norm(a.name), a.role))

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            items.add(
                (
                    "R",
                    norm(rel.name),
                    tuple(sorted(norm(e) for e in rel.entities)),
                    tuple(_norm_card(c) for c in rel.cardinality),
                    rel.weak,
                )
            )
        elif isinstance(rel, ISARelationship):
            # Models sometimes emit [] instead of bool/null for disjoint/total
            def _flag(v):
                if isinstance(v, bool) or v is None:
                    return v
                if isinstance(v, (list, dict)):
                    return None
                return bool(v)

            items.add(
                (
                    "I",
                    norm(rel.superclass),
                    tuple(sorted(norm(s) for s in rel.subclasses)),
                    _flag(rel.disjoint),
                    _flag(rel.total),
                )
            )
    return items


def graph_edit_distance(
    predicted: EERGraph,
    gold: EERGraph,
    *,
    normalize_labels: bool = True,
) -> Dict[str, float]:
    """
    Normalized graph edit distance between predicted and gold IR.

    Uses symmetric difference over structural tuples; normalized by |gold|.
    By default labels are normalized (case/underscore/synonym) so GED does not
    punish cosmetic renames that fact F1 already treats as matches.
    """
    pred_set = _structural_tuple(predicted, normalize_labels=normalize_labels)
    gold_set = _structural_tuple(gold, normalize_labels=normalize_labels)
    insertions = len(pred_set - gold_set)
    deletions = len(gold_set - pred_set)
    ged = insertions + deletions
    norm = ged / len(gold_set) if gold_set else 0.0
    # Also report raw (surface-form) GED for diagnostics
    if normalize_labels:
        raw = graph_edit_distance(predicted, gold, normalize_labels=False)
        raw_ged = raw["ged"]
        raw_norm = raw["ged_normalized"]
    else:
        raw_ged = ged
        raw_norm = norm
    return {
        "ged": ged,
        "ged_normalized": round(norm, 4),
        "insertions": insertions,
        "deletions": deletions,
        "ged_raw": raw_ged,
        "ged_raw_normalized": raw_norm,
        "normalize_labels": normalize_labels,
    }


def compile_to_ddl(graph: EERGraph) -> Tuple[bool, str, List[str]]:
    """
    Attempt Elmasri/Navathe-style E/R → relational mapping.

    Returns (success, ddl_sql, errors).  Does not invent keys for unresolved entities.
    """
    errors: List[str] = []
    statements: List[str] = []

    for name, ent in graph.entities.items():
        if not ent.primary_keys and ent.attributes:
            errors.append(f"Entity '{name}': cannot compile without primary key.")
            continue

        cols = []
        for attr in ent.attributes:
            dtype = attr.data_type or "TEXT"
            cols.append(f'  "{attr.name}" {dtype}')
        for pk in ent.primary_keys:
            if not any(a.name == pk for a in ent.attributes):
                cols.append(f'  "{pk}" TEXT')

        pk_clause = ", ".join(f'"{pk}"' for pk in ent.primary_keys) if ent.primary_keys else ""
        pk_sql = f", PRIMARY KEY ({pk_clause})" if pk_clause else ""
        col_sql = ",\n".join(cols) if cols else '  "_placeholder" TEXT'
        statements.append(f'CREATE TABLE "{name}" (\n{col_sql}{pk_sql}\n);')

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship) and len(rel.entities) == 2:
            e1, e2 = rel.entities
            if e1 in graph.entities and e2 in graph.entities:
                fk_table = e1
                ref_table = e2
                e1_keys = graph.entities[e1].primary_keys
                e2_keys = graph.entities[e2].primary_keys
                if e1_keys and e2_keys:
                    statements.append(
                        f'ALTER TABLE "{fk_table}" ADD FOREIGN KEY ("{e1_keys[0]}") '
                        f'REFERENCES "{ref_table}" ("{e2_keys[0]}");'
                    )

    success = len(errors) == 0 and len(statements) > 0
    return success, "\n".join(statements), errors


@dataclass
class EvaluationResult:
    """Full evaluation report for one (prediction, gold) pair."""

    fact_metrics: Dict[str, float] = field(default_factory=dict)
    ged_metrics: Dict[str, float] = field(default_factory=dict)
    validation: Dict[str, Any] = field(default_factory=dict)
    ddl_compilable: bool = False
    ddl_errors: List[str] = field(default_factory=list)
    human_style_score: float = 0.0
    faithfulness: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "fact_metrics": self.fact_metrics,
            "ged_metrics": self.ged_metrics,
            "validation": self.validation,
            "ddl_compilable": self.ddl_compilable,
            "ddl_errors": self.ddl_errors,
            "human_style_score": self.human_style_score,
            "faithfulness": self.faithfulness,
        }


def evaluate_prediction(
    predicted: EERGraph,
    gold: EERGraph,
    source_text: Optional[str] = None,
    canonicalizer: Optional[LabelCanonicalizer] = None,
    strict_validation: bool = False,
) -> EvaluationResult:
    """
    Run the full evaluation suite on a predicted graph against gold.
    """
    if canonicalizer:
        predicted = canonicalizer.canonicalize_graph(predicted)
        gold = canonicalizer.canonicalize_graph(gold)

    result = EvaluationResult()
    result.fact_metrics = fact_precision_recall_f1(predicted, gold)
    result.ged_metrics = graph_edit_distance(predicted, gold)

    report = validate_eer(predicted, strict=strict_validation)
    result.validation = report.to_dict()

    ddl_ok, _, ddl_errs = compile_to_ddl(predicted)
    result.ddl_compilable = ddl_ok
    result.ddl_errors = ddl_errs

    if canonicalizer:
        result.human_style_score = round(canonicalizer.human_style_score(predicted), 4)

    if source_text:
        result.faithfulness = faithfulness_against_text(predicted, source_text)

    return result


def evaluate_batch(
    predictions: List[EERGraph],
    golds: List[EERGraph],
    texts: Optional[List[str]] = None,
    canonicalizer: Optional[LabelCanonicalizer] = None,
) -> Dict[str, float]:
    """Aggregate evaluation metrics over a batch."""
    assert len(predictions) == len(golds)
    texts = texts or [None] * len(predictions)

    all_facts: Dict[str, List[float]] = {}
    geds: List[float] = []
    csr: List[float] = []
    ddl_ok = 0
    style: List[float] = []

    for pred, gold, text in zip(predictions, golds, texts):
        ev = evaluate_prediction(pred, gold, source_text=text, canonicalizer=canonicalizer)
        for k, v in ev.fact_metrics.items():
            all_facts.setdefault(k, []).append(v)
        geds.append(ev.ged_metrics["ged_normalized"])
        csr.append(ev.validation.get("constraint_satisfaction_rate", 0.0))
        if ev.ddl_compilable:
            ddl_ok += 1
        if ev.human_style_score:
            style.append(ev.human_style_score)

    n = len(predictions)
    agg = {
        "mean_ged_normalized": round(sum(geds) / n, 4) if n else 0.0,
        "mean_constraint_satisfaction_rate": round(sum(csr) / n, 4) if n else 0.0,
        "ddl_compilability_rate": round(ddl_ok / n, 4) if n else 0.0,
        "mean_human_style_score": round(sum(style) / len(style), 4) if style else 0.0,
    }
    for k, vals in all_facts.items():
        if k.endswith("_f1") or k in ("precision", "recall", "f1"):
            agg[f"mean_{k}"] = round(sum(vals) / len(vals), 4)

    return agg


def degradation_curve(
    results: List[Dict[str, Any]],
    x_key: str = "explicitness_rate",
    y_key: str = "f1",
    method_key: str = "pipeline",
    bin_width: float = 0.1,
) -> Dict[str, Any]:
    """
    Build degradation-curve data: accuracy vs measured channel parameter.

    x-axis is a computed number (e.g. explicitness_rate), not an assigned label.
    Returns binned means suitable for plotting pipeline vs baseline.
    """
    from collections import defaultdict

    bins: Dict[float, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for row in results:
        x = row.get("channel_params", {}).get(x_key)
        if x is None:
            x = row.get("complexity_axes", {}).get(x_key)
        y = row.get(method_key, {}).get("fact_metrics", {}).get(y_key)
        if x is None or y is None:
            continue
        bin_idx = round(round(x / bin_width) * bin_width, 2)
        bins[bin_idx][method_key].append(y)
        baseline_y = row.get("baseline", {}).get("fact_metrics", {}).get(y_key)
        if baseline_y is not None:
            bins[bin_idx]["baseline"].append(baseline_y)

    curve = []
    for bin_val in sorted(bins.keys()):
        entry = {"x": bin_val, "x_key": x_key}
        for method, vals in bins[bin_val].items():
            entry[f"{method}_mean_{y_key}"] = round(sum(vals) / len(vals), 4)
            entry[f"{method}_n"] = len(vals)
        curve.append(entry)

    return {"x_key": x_key, "y_key": y_key, "bin_width": bin_width, "curve": curve}
