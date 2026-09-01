"""
Text pool generation for noisy-channel dataset construction (v2).

For each gold graph G, generate a *pool* of candidate texts by varying
registers, lengths, and channel-realized corruption — without pre-assigning
noise tiers. Channel parameters θ are measured post-hoc on each (T, G).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .channel import ChannelParams, measure_channel
from .ir import EERGraph
from .style_exemplars import StyleExemplarBank
from .style_verify import score_style
from .text_generator import ComplexityProfile, generate_text


@dataclass
class TextCandidate:
    """One candidate text from the forward channel with measured θ."""

    text: str
    profile: Dict[str, Any]
    style_score: Dict[str, Any]
    channel: Dict[str, Any]
    variant: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "variant": self.variant,
            "profile": self.profile,
            "style_score": self.style_score,
            "channel": self.channel,
        }


@dataclass
class TextPool:
    """Pool of measured candidate texts for one gold graph."""

    record_id: str
    candidates: List[TextCandidate] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "channel_stats": self._pool_stats(),
        }

    def _pool_stats(self) -> dict:
        if not self.candidates:
            return {}
        expl = [c.channel.get("explicitness_rate", 0) for c in self.candidates]
        lex = [c.channel.get("lexical_distance", 0) for c in self.candidates]
        scatter = [c.channel.get("discourse_scatter", 0) for c in self.candidates]
        n = len(self.candidates)
        return {
            "count": n,
            "explicitness_mean": round(sum(expl) / n, 4),
            "explicitness_min": round(min(expl), 4),
            "explicitness_max": round(max(expl), 4),
            "lexical_distance_mean": round(sum(lex) / n, 4),
            "discourse_scatter_mean": round(sum(scatter) / n, 4),
        }

    def best_human_style(self) -> Optional[TextCandidate]:
        """Return highest-scoring candidate that passes style verification."""
        passing = [c for c in self.candidates if c.style_score.get("passes")]
        if not passing:
            return self.candidates[0] if self.candidates else None
        return min(passing, key=lambda c: c.style_score.get("llm_likeness", 1.0))


# Generation variants: different channel-realized corruption without labeled tiers
VARIANTS = [
    ("formal_brief", ComplexityProfile(constraint_explicitness=0.95, include_participation=True, seed=1)),
    ("standard", ComplexityProfile(constraint_explicitness=0.80, seed=42)),
    ("underspecified", ComplexityProfile(constraint_explicitness=0.45, include_cardinality=False, seed=7)),
    ("sparse", ComplexityProfile(constraint_explicitness=0.30, include_isa=False, include_weak_entities=False, seed=13)),
    ("verbose", ComplexityProfile(constraint_explicitness=0.70, sentence_count_target=20, seed=99)),
    ("minimal", ComplexityProfile(constraint_explicitness=0.55, sentence_count_target=4, seed=21)),
]


def _apply_style_opening(text: str, style_prefix: str) -> str:
    """Prepend style-conditioned opening while keeping G-derived content."""
    if style_prefix.startswith("Write in"):
        return f"{style_prefix}\n\n{text}"
    return text


def generate_text_pool(
    graph: EERGraph,
    record_id: str,
    pool_size: int = 6,
    exemplar_bank: Optional[StyleExemplarBank] = None,
    use_nli: bool = True,
    require_style_pass: bool = False,
    use_llm: bool = True,
    model: Optional[str] = None,
) -> TextPool:
    """
    Generate a pool of candidate texts for graph G and measure θ on each.

    Default path: LLM + RAG (``use_llm=True``). Set ``use_llm=False`` for legacy
    template generation (deprecated — for offline smoke tests only).
    """
    if use_llm:
        return _generate_text_pool_llm(
            graph, record_id, pool_size=pool_size, model=model
        )

    bank = exemplar_bank or StyleExemplarBank()
    entity_names = list(graph.entities.keys())
    exemplars = bank.get_for_graph(entity_names, source=graph.source)
    style_prefix = bank.style_prefix(exemplars)

    pool = TextPool(record_id=record_id)
    variants = VARIANTS[:pool_size]

    for variant_name, profile in variants:
        base = generate_text(graph, profile)
        text = _apply_style_opening(base["text"], style_prefix)

        # Lexical corruption variant: randomly paraphrase entity names
        if variant_name == "underspecified" and entity_names:
            rng = random.Random(profile.seed)
            for name in entity_names[:3]:
                if rng.random() < 0.3:
                    alias = name.lower().replace("_", " ")
                    text = text.replace(name, alias)

        style = score_style(text)
        if require_style_pass and not style.passes:
            continue

        channel = measure_channel(text, graph, use_nli=use_nli)
        pool.candidates.append(
            TextCandidate(
                text=text,
                profile=base.get("profile", profile.to_dict()),
                style_score=style.to_dict(),
                channel=channel.to_dict(),
                variant=variant_name,
            )
        )

    return pool


def _generate_text_pool_llm(
    graph: EERGraph,
    record_id: str,
    pool_size: int = 6,
    model: Optional[str] = None,
) -> TextPool:
    """Wrap LLM+RAG generator output as a TextPool."""
    from .llm_text_generator import generate_text_pool_llm

    raw = generate_text_pool_llm(graph, record_id, pool_size=pool_size, model=model)
    pool = TextPool(record_id=record_id)
    for cand in raw.get("candidates", []):
        if "text" not in cand:
            continue
        pool.candidates.append(
            TextCandidate(
                text=cand["text"],
                profile={"register": cand.get("register", ""), "generation": "llm_rag"},
                style_score=cand.get("style_score", {}),
                channel=cand.get("channel", {}),
                variant=cand.get("register", cand.get("variant", "")),
            )
        )
    return pool
