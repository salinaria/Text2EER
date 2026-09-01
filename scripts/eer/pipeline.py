"""
Text-to-EERD two-stage pipeline: LLM extractor + deterministic canonicalizer/validator.

Stage 1 (extractor): recall-optimized LLM output → raw candidate graph.
Stage 2 (canonicalizer + validator): deterministic, auditable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .baseline import BaselineResult, run_baseline
from .canonicalize import LabelCanonicalizer
from .extractor import ExtractorResult, extract_from_text
from .ir import EERGraph, from_dict, to_dict
from .normalize import normalize_ground_truth
from .schema_convert import detect_format, to_canonical
from .validator import ValidationReport, validate_eer


@dataclass
class PipelineResult:
    """Output of the canonicalizer + validator stage."""

    graph: EERGraph
    canonical_json: Dict[str, Any]
    validation: ValidationReport
    stage: str = "canonicalized"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "graph": to_dict(self.graph),
            "validation": self.validation.to_dict(),
            "stage": self.stage,
            "notes": self.notes,
        }


@dataclass
class FullPipelineResult:
    """Combined Stage 1 + Stage 2 output."""

    extractor: ExtractorResult
    pipeline: PipelineResult
    ablation_no_validator: Optional[PipelineResult] = None

    def to_dict(self) -> dict:
        out = {
            "extractor_model": self.extractor.model,
            "raw": self.extractor.raw_json,
            "canonical": self.pipeline.canonical_json,
            "validation": self.pipeline.validation.to_dict(),
            "notes": self.extractor.notes + self.pipeline.notes,
        }
        if self.ablation_no_validator:
            out["ablation_no_validator"] = self.ablation_no_validator.to_dict()
        return out


def canonicalize_and_validate(
    raw: Dict[str, Any],
    canonicalizer: Optional[LabelCanonicalizer] = None,
    source_text: Optional[str] = None,
    strict: bool = False,
    skip_unresolved_marking: bool = False,
) -> PipelineResult:
    """
    Stage 2: convert raw LLM output to canonical IR, canonicalize labels, validate.

    Underspecified constraints are marked ``unresolved`` — never invented.
    """
    notes: List[str] = []
    fmt = detect_format(raw)

    if fmt == "conceptual":
        graph = normalize_ground_truth(raw, source="extractor", source_id="")
    elif fmt == "relational":
        graph = to_canonical(raw, source="extractor", source_id="")
    else:
        notes.append("Unknown format; attempting conceptual parse.")
        graph = normalize_ground_truth(raw, source="extractor", source_id="")

    if canonicalizer:
        graph = canonicalizer.canonicalize_graph(graph)

    if source_text and not skip_unresolved_marking:
        _mark_unresolved_from_text(graph, source_text, notes)

    report = validate_eer(graph, strict=strict)

    return PipelineResult(
        graph=graph,
        canonical_json=to_dict(graph),
        validation=report,
        notes=notes,
    )


def run_full_pipeline(
    text: str,
    canonicalizer: Optional[LabelCanonicalizer] = None,
    model: Optional[str] = None,
    run_ablation: bool = True,
) -> FullPipelineResult:
    """
    Execute the complete two-stage Text-to-EERD pipeline.

    Stage 1: recall-optimized LLM extraction.
    Stage 2: deterministic canonicalization + validation.
    Optionally runs ablation (same raw output, validator disabled).
    """
    extractor_result = extract_from_text(text, model=model)
    pipeline_result = canonicalize_and_validate(
        extractor_result.raw_json,
        canonicalizer=canonicalizer,
        source_text=text,
    )

    ablation = None
    if run_ablation:
        ablation = canonicalize_and_validate(
            extractor_result.raw_json,
            canonicalizer=None,
            source_text=None,
            skip_unresolved_marking=True,
        )

    return FullPipelineResult(
        extractor=extractor_result,
        pipeline=pipeline_result,
        ablation_no_validator=ablation,
    )


def run_baseline_pipeline(
    text: str,
    model: Optional[str] = None,
) -> BaselineResult:
    """Run vanilla one-shot baseline (no validator)."""
    return run_baseline(text, model=model)


def _mark_unresolved_from_text(graph: EERGraph, text: str, notes: List[str]) -> None:
    """
    Flag constraints not entailed by source text as unresolved.

    Lightweight keyword check; replace with NLI entailment in production.
    """
    text_lower = text.lower()
    for rel in graph.relationships:
        from .ir import BinaryRelationship, ISARelationship

        if isinstance(rel, BinaryRelationship):
            if rel.cardinality and not any(
                w in text_lower for w in ("cardinal", "multiplic", "one", "many", "1:", "n:")
            ):
                if "cardinality" not in rel.unresolved:
                    rel.unresolved.append("cardinality")
                    notes.append(
                        f"Inferred cardinality for '{rel.name}' not stated in text → unresolved."
                    )

        elif isinstance(rel, ISARelationship):
            if rel.disjoint is None and "disjoint" not in text_lower and "overlapping" not in text_lower:
                if "isa_disjoint" not in rel.unresolved:
                    rel.unresolved.append("isa_disjoint")
            if rel.total is None and "total" not in text_lower and "partial" not in text_lower:
                if "isa_total" not in rel.unresolved:
                    rel.unresolved.append("isa_total")


def load_raw_json(path: str) -> Dict[str, Any]:
    """Load a raw extractor output JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
