"""
Grammar-constrained decoding: restrict output to WF(G).

WF(G) is the well-formedness predicate from formal EER theory — a hard
support constraint, not a tunable heuristic. The validator implements WF(G);
this module wires it into approximate MAP inference:

  Ĝ = argmax_G [ log P(T|G) + log P(G) ]  s.t.  WF(G)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .channel import log_likelihood_proxy, measure_channel
from .ir import EERGraph, from_dict, to_dict
from .pipeline import canonicalize_and_validate
from .prior import SchemaPrior
from .validator import ValidationReport, validate_eer


@dataclass
class MAPResult:
    """Result of constrained MAP inference over candidate graphs."""

    graph: EERGraph
    canonical_json: Dict[str, Any]
    validation: ValidationReport
    log_p_t_given_g: float = 0.0
    log_p_g: float = 0.0
    map_score: float = 0.0
    wf_satisfied: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "canonical": self.canonical_json,
            "validation": self.validation.to_dict(),
            "log_p_t_given_g": self.log_p_t_given_g,
            "log_p_g": self.log_p_g,
            "map_score": self.map_score,
            "wf_satisfied": self.wf_satisfied,
            "notes": self.notes,
        }


def wf_predicate(graph: EERGraph, strict: bool = False) -> ValidationReport:
    """
    Well-formedness predicate WF(G).

    Returns validation report; WF(G) holds when report.valid is True.
    """
    return validate_eer(graph, strict=strict)


def map_decode(
    raw_candidates: List[Dict[str, Any]],
    source_text: str,
    prior: Optional[SchemaPrior] = None,
    canonicalizer=None,
    require_wf: bool = True,
) -> MAPResult:
    """
    Approximate MAP decode: select best candidate satisfying WF(G).

    Score = log P(T|G) + log P(G) where:
      log P(T|G) ≈ channel log-likelihood proxy from measured θ
      log P(G)   ≈ empirical structural prior
    """
    best: Optional[MAPResult] = None

    for raw in raw_candidates:
        pipe = canonicalize_and_validate(
            raw,
            canonicalizer=canonicalizer,
            source_text=source_text,
        )
        wf = wf_predicate(pipe.graph)

        if require_wf and not wf.valid:
            continue

        channel = measure_channel(source_text, pipe.graph, use_nli=False)
        log_ptg = log_likelihood_proxy(source_text, pipe.graph, channel)
        log_pg = prior.log_prior(pipe.graph) if prior else 0.0
        score = log_ptg + log_pg

        result = MAPResult(
            graph=pipe.graph,
            canonical_json=pipe.canonical_json,
            validation=wf,
            log_p_t_given_g=log_ptg,
            log_p_g=log_pg,
            map_score=round(score, 4),
            wf_satisfied=wf.valid,
            notes=pipe.notes,
        )
        if best is None or result.map_score > best.map_score:
            best = result

    if best is None and raw_candidates:
        # Fallback: return best-scoring even if WF violated (for ablation)
        raw = raw_candidates[0]
        pipe = canonicalize_and_validate(raw, canonicalizer=canonicalizer, source_text=source_text)
        wf = wf_predicate(pipe.graph)
        channel = measure_channel(source_text, pipe.graph, use_nli=False)
        log_ptg = log_likelihood_proxy(source_text, pipe.graph, channel)
        log_pg = prior.log_prior(pipe.graph) if prior else 0.0
        best = MAPResult(
            graph=pipe.graph,
            canonical_json=pipe.canonical_json,
            validation=wf,
            log_p_t_given_g=log_ptg,
            log_p_g=log_pg,
            map_score=round(log_ptg + log_pg, 4),
            wf_satisfied=wf.valid,
            notes=["WF fallback: no candidate satisfied WF(G)"],
        )

    return best
