"""
Human text as controlled paraphrase of technical text.

Separates register/noise from completeness: every gold fact must remain
recoverable (soft match), while surface form is storytelling / layperson.

Old independent generator (human_text_generator.py) is kept for ablation.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .channel import measure_channel
from .eval_methods.triple_extraction import missing_soft_facts, score_triple_extraction
from .ir import EERGraph
from .llm_client import call_llm
from .llm_text_generator import graph_to_prompt_facts
from .style_verify import score_style


NOISE_TRANSFORMS: Dict[str, str] = {
    "indirection": (
        "Replace canonical relation verbs with situational / narrative descriptions "
        "(e.g. 'buys' → 'go look at books and decide which one to get')."
    ),
    "distribution": (
        "Split each important fact across multiple sentences or a short anecdote — "
        "do not pack one clean clause per fact."
    ),
    "implicitness": (
        "Drop explicit connector wording that screams 'relationship'; force the "
        "reader to infer links from context."
    ),
    "nontechnical_vocab": (
        "Swap any database-adjacent words (ID, record, entity, field, table) for "
        "everyday domain words."
    ),
    "reordering": (
        "Bury key facts mid-paragraph; do not put them all in opening topic sentences."
    ),
}


SYSTEM_STORYTELLER = """You are a non-technical person who knows nothing about databases,
ERDs, SQL, or schemas. You explain what information matters using everyday storytelling —
like talking to a friend about how your work or life actually goes.

You will rewrite a TECHNICAL requirements paragraph into YOUR voice.
CRITICAL: every fact in the technical source must remain recoverable, even if
indirectly. You may obscure, distribute, use anecdote and indirection — but you
must NOT omit information."""


STYLE_RULES = """
STYLE:
- First person or casual narrative. Sound human, not like a textbook.
- Aim for about 200–450 words. Completeness matters more than brevity. Hard cap ~500 words.
- NEVER use markdown (*, **, _, #, backticks) or ALL-CAPS emphasis.
- NEVER use: entity, attribute, relationship, cardinality, primary key, foreign key,
  weak entity, schema, ERD, normalization, table, tuple, participation.
- Output ONLY the prose. No title, no bullet inventory, no meta commentary.
"""


def _strip_markdown(text: str) -> str:
    """Remove accidental markdown emphasis."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def pick_noise_transforms(record_id: str, k: int = 3) -> List[str]:
    """Deterministic noise menu subset for a record."""
    rng = random.Random(hash(record_id) & 0xFFFFFFFF)
    keys = list(NOISE_TRANSFORMS.keys())
    rng.shuffle(keys)
    return keys[: max(2, min(k, len(keys)))]


def coverage_passes(
    human_soft: float,
    tech_soft: float,
    abs_floor: float = 0.70,
    rel_floor: float = 0.85,
    max_drop: float = 0.08,
) -> bool:
    """
    Accept if soft recall stays near the technical baseline.

    Requires absolute floor and near-parity with tech soft recall.
    """
    if human_soft < abs_floor:
        return False
    need = max(rel_floor * tech_soft, tech_soft - max_drop)
    return human_soft >= need


@dataclass
class ParaphraseResult:
    text: str
    noise_transforms: List[str]
    attempts: int
    accepted: bool
    tech_soft_recall: float
    human_soft_recall: float
    human_literal_recall: float
    best_soft_recall: float
    missing_on_accept: List[str] = field(default_factory=list)
    channel: Dict[str, Any] = field(default_factory=dict)
    style: Dict[str, Any] = field(default_factory=dict)
    generation: str = "paraphrase_of_tech_v1"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "generation": self.generation,
            "noise_transforms": self.noise_transforms,
            "attempts": self.attempts,
            "accepted": self.accepted,
            "coverage_gate": {
                "tech_soft_recall": self.tech_soft_recall,
                "human_soft_recall": self.human_soft_recall,
                "human_literal_recall": self.human_literal_recall,
                "best_soft_recall": self.best_soft_recall,
                "missing": self.missing_on_accept,
            },
            "channel": self.channel,
            "style": self.style,
        }


def _build_paraphrase_messages(
    technical: str,
    facts: str,
    noise_keys: Sequence[str],
    missing: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    """Build paraphrase or repair messages."""
    noise_block = "\n".join(
        f"- {NOISE_TRANSFORMS[k]}" for k in noise_keys if k in NOISE_TRANSFORMS
    )
    repair = ""
    if missing:
        repair = (
            "\nThe previous draft was MISSING these recoverable facts "
            "(rewrite so each is clearly inferable from your story):\n"
            + "\n".join(f"  * {m}" for m in missing)
            + "\n"
        )

    user = f"""{STYLE_RULES}

NOISE TRANSFORMS TO APPLY (keep facts recoverable):
{noise_block}
{repair}
TECHNICAL SOURCE (rewrite this — do not copy phrasing):
---
{technical[:3500]}
---

GOLD FACT CHECKLIST (must all remain recoverable somehow):
{facts[:2500]}

Write the human storytelling version now."""

    return [
        {"role": "system", "content": SYSTEM_STORYTELLER + "\n" + STYLE_RULES},
        {"role": "user", "content": user},
    ]


def generate_human_paraphrase(
    graph: EERGraph,
    technical_text: str,
    record_id: str,
    model: Optional[str] = None,
    max_attempts: int = 3,
    temperature: float = 0.85,
    noise_keys: Optional[Sequence[str]] = None,
    generation: str = "paraphrase_of_tech_v1",
) -> ParaphraseResult:
    """
    Paraphrase technical text into lay storytelling with a soft-coverage gate.

    Retries with a repair prompt listing missing soft facts when the gate fails.
    Keeps the best soft-recall attempt if all attempts fail the gate.

    If ``noise_keys`` is provided, apply exactly those transforms (ablation);
    otherwise pick a deterministic 3-of-5 menu from ``record_id``.
    """
    tech_score = score_triple_extraction(graph, technical_text, mode="soft")
    tech_soft = float(tech_score.get("core_triple_recall_soft") or 0.0)
    facts = graph_to_prompt_facts(graph)
    if noise_keys is None:
        noise = pick_noise_transforms(record_id)
    else:
        noise = [k for k in noise_keys if k in NOISE_TRANSFORMS]
        if not noise:
            raise ValueError(f"No valid noise keys in {noise_keys!r}")

    best_text = ""
    best_soft = -1.0
    best_lit = 0.0
    best_missing: List[str] = []
    missing: List[str] = []
    attempts = 0
    accepted = False
    final_text = ""
    final_soft = 0.0
    final_lit = 0.0
    temp = temperature

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        messages = _build_paraphrase_messages(
            technical_text, facts, noise, missing=missing or None
        )
        # Ablation: tell the model to apply ONLY the listed transform(s).
        if noise_keys is not None:
            messages = [
                messages[0],
                {
                    "role": "user",
                    "content": (
                        messages[1]["content"]
                        + "\n\nIMPORTANT: Apply ONLY the noise transform(s) listed above. "
                        "Do not invent extra storytelling tricks beyond those."
                    ),
                },
            ]
        raw = call_llm(
            messages, model=model, task="text_generation", temperature=temp
        )
        text = _strip_markdown(raw.strip() if isinstance(raw, str) else str(raw))
        words = text.split()
        if len(words) > 520:
            text = " ".join(words[:500]).rstrip(",;:") + "."

        scored = score_triple_extraction(graph, text, mode="soft")
        soft = float(scored.get("core_triple_recall_soft") or 0.0)
        lit = float(scored.get("core_triple_recall") or 0.0)
        miss = missing_soft_facts(graph, text)

        if soft > best_soft:
            best_soft = soft
            best_text = text
            best_lit = lit
            best_missing = miss

        if coverage_passes(soft, tech_soft):
            accepted = True
            final_text = text
            final_soft = soft
            final_lit = lit
            best_missing = miss
            break

        missing = miss
        # Slightly lower temperature on repair for more compliance
        temp = max(0.5, temp - 0.1)

    if not accepted:
        final_text = best_text
        final_soft = max(best_soft, 0.0)
        final_lit = best_lit

    ch = measure_channel(final_text, graph, use_nli=False)
    ch_dict = ch.to_dict()
    ch_dict["noise_level"] = ch.noise_level
    ch_dict.pop("fact_details", None)

    return ParaphraseResult(
        text=final_text,
        noise_transforms=list(noise),
        attempts=attempts,
        accepted=accepted,
        tech_soft_recall=round(tech_soft, 4),
        human_soft_recall=round(final_soft, 4),
        human_literal_recall=round(final_lit, 4),
        best_soft_recall=round(max(best_soft, final_soft), 4),
        missing_on_accept=best_missing[:12],
        channel=ch_dict,
        style=score_style(final_text).to_dict(),
        generation=generation,
    )
