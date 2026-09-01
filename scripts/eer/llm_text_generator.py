"""
LLM + RAG text generation from gold EER graphs (v2 forward channel).

Replaces template-based generation. For each gold graph G:
  1. RAG-retrieve style exemplars from instructions.csv
  2. Prompt Llama 4 to write human requirements prose describing G
  3. Generate a pool with varied register prompts (all via LLM)
  4. Measure channel θ post-hoc — noise is never pre-assigned
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .channel import measure_channel
from .ir import BinaryRelationship, EERGraph, ISARelationship
from .llm_client import call_llm
from .rag_store import RagStore
from .style_verify import score_style


# Register variants — each is a different LLM system prompt, NOT template fill
REGISTER_PROMPTS = {
    "textbook_case": (
        "You are writing a textbook case-study paragraph describing database requirements "
        "for an E/R diagram exercise. Write naturally, as a human instructor would."
    ),
    "project_brief": (
        "You are a client writing a freelance project brief describing what database "
        "schema you need. Be concrete but write in plain professional prose."
    ),
    "forum_post": (
        "You are posting on a developer forum asking for help designing a database. "
        "Write casually but include all the structural requirements."
    ),
    "underspecified": (
        "You are describing database needs informally — mention entities and relationships "
        "but deliberately omit some cardinalities and keys unless they are obvious from context."
    ),
    "formal_spec": (
        "You are writing a formal software requirements specification section for a "
        "database module. Use precise language and state constraints explicitly."
    ),
    "minimal": (
        "Write the shortest possible natural-language description that still mentions "
        "every entity and relationship. Skip attributes unless they are keys."
    ),
}


def graph_to_prompt_facts(graph: EERGraph) -> str:
    """Serialize gold graph G as structured facts for the LLM prompt."""
    lines = ["SCHEMA FACTS (describe ALL of these in your text):"]

    for name, ent in graph.entities.items():
        attrs = [a.name for a in ent.attributes if a.role == "simple"]
        parts = [f"Entity: {name}"]
        if attrs:
            parts.append(f"attributes: {', '.join(attrs)}")
        if ent.primary_keys:
            parts.append(f"primary key: {', '.join(ent.primary_keys)}")
        if ent.weak:
            parts.append("WEAK ENTITY")
        composite = [a for a in ent.attributes if a.role == "composite"]
        for c in composite:
            parts.append(f"composite {c.name}: {', '.join(c.composite_of or [])}")
        lines.append("  - " + "; ".join(parts))

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            card = ""
            if rel.cardinality:
                card = f"; cardinalities: {dict(zip(rel.entities, rel.cardinality))}"
            lines.append(f"  - Relationship {rel.name} connects {', '.join(rel.entities)}{card}")
        elif isinstance(rel, ISARelationship):
            lines.append(
                f"  - ISA: {', '.join(rel.subclasses)} specialize {rel.superclass}"
            )

    return "\n".join(lines)


def _build_generation_prompt(
    graph: EERGraph,
    register: str,
    rag_context: str,
) -> List[Dict[str, str]]:
    """Build LLM messages for one register variant."""
    system = REGISTER_PROMPTS.get(register, REGISTER_PROMPTS["project_brief"])
    facts = graph_to_prompt_facts(graph)

    user = f"""Use the retrieved style exemplars below ONLY for register/tone — do NOT copy their content.
Your content must come exclusively from the SCHEMA FACTS.

RAG STYLE EXEMPLARS:
{rag_context}

{facts}

Write a natural-language database requirements description covering the schema facts above.
Output ONLY the requirements prose — no JSON, no bullet lists unless natural for the register.
Do not mention that you were given schema facts or exemplars."""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


@dataclass
class LlmTextCandidate:
    text: str
    register: str
    rag_doc_ids: List[str]
    style_score: Dict[str, Any]
    channel: Dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "variant": self.register,
            "register": self.register,
            "rag_doc_ids": self.rag_doc_ids,
            "style_score": self.style_score,
            "channel": self.channel,
            "generation": "llm_rag",
        }


def generate_text_llm(
    graph: EERGraph,
    register: str = "project_brief",
    rag: Optional[RagStore] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
) -> LlmTextCandidate:
    """Generate one NL text sample via LLM + RAG for graph G."""
    rag = rag or RagStore().index()
    docs = rag.retrieve(graph, k=3)
    messages = _build_generation_prompt(graph, register, rag.format_context(docs))

    text = call_llm(messages, model=model, task="text_generation", temperature=temperature)
    text = text.strip()

    style = score_style(text)
    channel = measure_channel(text, graph, use_nli=False)

    return LlmTextCandidate(
        text=text,
        register=register,
        rag_doc_ids=[d.doc_id for d in docs],
        style_score=style.to_dict(),
        channel=channel.to_dict(),
    )


def generate_text_pool_llm(
    graph: EERGraph,
    record_id: str,
    pool_size: int = 5,
    registers: Optional[List[str]] = None,
    model: Optional[str] = None,
    rag: Optional[RagStore] = None,
) -> Dict[str, Any]:
    """
    Generate a pool of LLM+RAG texts for graph G.

    Each candidate uses a different register prompt; θ measured post-hoc.
    """
    rag = rag or RagStore().index()
    registers = registers or list(REGISTER_PROMPTS.keys())[:pool_size]

    candidates = []
    for reg in registers:
        try:
            cand = generate_text_llm(graph, register=reg, rag=rag, model=model)
            candidates.append(cand.to_dict())
        except Exception as exc:
            candidates.append({"register": reg, "error": str(exc), "generation": "llm_rag"})

    valid = [c for c in candidates if "text" in c]
    best = min(valid, key=lambda c: c.get("style_score", {}).get("llm_likeness", 1.0)) if valid else None

    return {
        "record_id": record_id,
        "generation_method": "llm_rag",
        "candidates": candidates,
        "selected_text": best["text"] if best else None,
        "selected_channel": best.get("channel", {}) if best else {},
        "channel_stats": _pool_stats(valid),
    }


def _pool_stats(candidates: List[dict]) -> dict:
    if not candidates:
        return {}
    expl = [c["channel"]["explicitness_rate"] for c in candidates if c.get("channel")]
    return {
        "count": len(candidates),
        "explicitness_mean": round(sum(expl) / len(expl), 4) if expl else 0,
        "explicitness_min": round(min(expl), 4) if expl else 0,
        "explicitness_max": round(max(expl), 4) if expl else 0,
    }
