"""
Human-style NL text generation from gold EER graphs.

Chatty layperson voice (story / email / meeting) — but SHORT.
No database jargon, no markdown drama.
Existing technical texts in Dataset/texts/ are preserved.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .channel import measure_channel
from .ir import EERGraph
from .llm_client import call_llm
from .llm_text_generator import graph_to_prompt_facts
from .rag_store import RagStore
from .style_verify import score_style


# Chatty voice variants — keep the personality, not the essay length
HUMAN_VOICE_PROMPTS = {
    "layperson_story": """You are a non-technical small-business owner describing what you need
tracked in a computer system. You know nothing about databases, ERDs, or SQL.
Write in first person. Open with a tiny real-world hook (one sentence), then cover the facts.
Sound chatty and human — mix a long sentence with a short one. Everyday words only.""",

    "manager_email": """You are a department manager writing a casual email to an IT contractor.
You are NOT a database person. Jump between a concrete example and a vague bit.
Keep it warm and chatty, but do not ramble. Sign off informally. No bullet lists.""",

    "verbal_meeting": """You are explaining your data needs out loud in a meeting with a developer.
Speak like a normal person — a little hesitant, sometimes repeating, sometimes very specific
about one thing then glossing over another. No technical schema vocabulary.""",

    "confused_client": """You are a client who barely understands computers but knows your business well.
Describe what information matters with plain language and one or two concrete daily-work examples.
Chatty is good; a novel is not. Some detail, some "oh and we also need to track X somehow".""",
}

HUMAN_STYLE_RULES = """
STRICT STYLE RULES:
- Sound human and CHATTY — like talking to a coworker — NOT like a textbook or a dry list.
- Keep it SHORT: aim for about 150–250 words. Hard cap: 280 words. Do not write essays.
- One short opening hook is fine; no multi-paragraph backstory, no tangents that bury the facts.
- NEVER use markdown: no *, **, _, #, backticks, or decorative bullet symbols.
- NEVER shout with ALL CAPS for emphasis. No fake "IMPORTANT NOTE" drama.
- NEVER use: entity, attribute, relationship, cardinality, primary key, foreign key,
  weak entity, schema, ERD, normalization, table, tuple, participation.
- Say it plainly: people, records, info about X, linked to, each X has one Y.
- Natural markers are good: "I think", "basically", "the main thing is" — sparingly.
- Cover ALL schema facts below inside natural speech — not as a structured inventory list.
- Output ONLY the prose. No title, no JSON, no meta comments.
"""


def _pick_voice(record_id: str) -> str:
    """Deterministic voice variant per record for diversity."""
    rng = random.Random(hash(record_id) & 0xFFFFFFFF)
    return rng.choice(list(HUMAN_VOICE_PROMPTS.keys()))


def _strip_markdown_drama(text: str) -> str:
    """Remove accidental markdown emphasis the model still emits."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def _build_human_prompt(
    graph: EERGraph,
    voice: str,
    rag_context: str,
    technical_reference: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build messages for short-but-chatty layperson-style generation."""
    system = HUMAN_VOICE_PROMPTS.get(voice, HUMAN_VOICE_PROMPTS["layperson_story"])
    facts = graph_to_prompt_facts(graph)

    avoid_block = ""
    if technical_reference:
        avoid_block = f"""
AVOID THIS ROBOTIC STYLE (do not copy — write differently, more human, but shorter):
---
{technical_reference[:600]}
---
"""

    user = f"""{HUMAN_STYLE_RULES}
{avoid_block}
STYLE EXEMPLARS (tone only — match the chatty feel, NOT their length if long):
{rag_context[:800]}

Everything below MUST appear somehow, in layperson language:
{facts}

Write the description now (chatty, ≤280 words, no stars/markdown)."""

    return [
        {"role": "system", "content": system + "\n" + HUMAN_STYLE_RULES},
        {"role": "user", "content": user},
    ]


@dataclass
class HumanTextCandidate:
    text: str
    voice: str
    rag_doc_ids: List[str]
    style_score: Dict[str, Any]
    channel: Dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "voice": self.voice,
            "generation": "llm_rag_human",
            "rag_doc_ids": self.rag_doc_ids,
            "style_score": self.style_score,
            "channel": self.channel,
        }


def generate_human_text_llm(
    graph: EERGraph,
    record_id: str,
    rag: Optional[RagStore] = None,
    model: Optional[str] = None,
    technical_reference: Optional[str] = None,
    temperature: float = 0.85,
) -> HumanTextCandidate:
    """Generate one short-but-chatty layperson-style NL text for graph G."""
    rag = rag or RagStore().index()
    voice = _pick_voice(record_id)
    docs = rag.retrieve(graph, k=3)
    messages = _build_human_prompt(
        graph, voice, rag.format_context(docs), technical_reference=technical_reference
    )

    text = call_llm(messages, model=model, task="text_generation", temperature=temperature)
    text = _strip_markdown_drama(text.strip())

    # Soft trim if model ignores the length cap (keep sentence-ish ending)
    words = text.split()
    if len(words) > 300:
        text = " ".join(words[:280]).rstrip(",;:") + "."

    style = score_style(text)
    channel = measure_channel(text, graph, use_nli=False)

    return HumanTextCandidate(
        text=text,
        voice=voice,
        rag_doc_ids=[d.doc_id for d in docs],
        style_score=style.to_dict(),
        channel=channel.to_dict(),
    )
