"""
Noisy-channel formalism for Text-to-EERD (v2).

Latent well-formed EER graph G; text T ~ P(T | G, θ).
Dataset construction samples the forward channel; inference approximates
  Ĝ = argmax_G P(T|G) · P(G)  s.t.  WF(G).

Channel parameters θ are measured post-hoc from (T, G) — never assigned
as discrete noise labels during generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from .discourse import measure_discourse_scatter
from .ir import EERGraph
from .lexical import measure_lexical_distance
from .nli_scorer import measure_explicitness


@dataclass
class ChannelParams:
    """
    Measured channel corruption/style parameters for pair (T, G).

    All values are continuous and computed after text generation.
    """

    explicitness_rate: float = 0.0
    world_knowledge_rate: float = 0.0
    absent_rate: float = 0.0
    lexical_distance: float = 0.0
    discourse_scatter: float = 0.0
    fact_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def noise_level(self) -> float:
        """
        Scalar channel noise proxy: higher = noisier text relative to G.

        Combines low explicitness, high lexical distance, high scatter.
        Not used for bucketing — only for degradation-curve x-axis.
        """
        return round(
            (1.0 - self.explicitness_rate) * 0.5
            + self.lexical_distance * 0.3
            + min(self.discourse_scatter / 10.0, 1.0) * 0.2,
            4,
        )


def measure_channel(text: str, graph: EERGraph, use_nli: bool = True) -> ChannelParams:
    """
    Measure channel parameters θ for a (text, graph) pair.

    Returns explicitness_rate, lexical_distance, discourse_scatter, and
    per-fact entailment breakdown (explicit / world-knowledge / absent).
    """
    expl = measure_explicitness(text, graph, use_nli=use_nli)
    lex = measure_lexical_distance(text, graph)
    scatter = measure_discourse_scatter(text, graph)

    return ChannelParams(
        explicitness_rate=expl["explicitness_rate"],
        world_knowledge_rate=expl["world_knowledge_rate"],
        absent_rate=expl["absent_rate"],
        lexical_distance=lex["mean_distance"],
        discourse_scatter=scatter["mean_scatter"],
        fact_details=expl.get("fact_details", []),
    )


def log_likelihood_proxy(text: str, graph: EERGraph, params: Optional[ChannelParams] = None) -> float:
    """
    Approximate log P(T | G) from measured channel parameters.

    Used as GRPO / reward-guided decoding faithfulness term.
    """
    params = params or measure_channel(text, graph)
    return round(
        params.explicitness_rate * 2.0
        - params.lexical_distance
        - params.discourse_scatter * 0.1
        - params.absent_rate,
        4,
    )
