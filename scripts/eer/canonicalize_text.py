"""
Pre-extraction register canonicalization.

Rewrites noisy / storytelling requirements into canonical technical prose
before diagram extraction. Targets the shared distance-from-canonical-form
mechanism (vocab, connectors, sentence–fact binding) rather than one
adversarial pattern.

Methods
-------
- ``default``: single-pass technical rewrite. May optionally inject gold
  facts (legacy scaffold; not a fair intervention).
- ``strict``: no-gold single-pass with zero-omission + one-fact-per-sentence
  constraints (anti-summarizer).
- ``twostep``: zero-shot atomic fact extraction, then rewrite from that list only.
- ``twostep_strict``: same two-step flow with stricter extract + cover-all rewrite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .eval_methods.triple_extraction import missing_soft_facts, score_triple_extraction
from .ir import EERGraph
from .llm_client import call_llm
from .llm_text_generator import graph_to_prompt_facts

# Public method names for CLI / experiment runners.
REWRITE_METHODS = (
    "default",
    "strict",
    "twostep",
    "twostep_strict",
)


def _strip_markdown(text: str) -> str:
    """Remove accidental markdown emphasis from rewrites."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def _normalize_fact_list(raw: str) -> str:
    """Normalize LLM fact-list output into plain numbered lines (no fences)."""
    text = _strip_markdown(raw or "")
    text = re.sub(r"^```(?:\w+)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    lines: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # Drop common heading fluff.
        if s.lower().startswith(("fact list", "atomic facts", "extracted facts")):
            continue
        lines.append(s)
    return "\n".join(lines).strip()


SYSTEM_CANONICAL = """You rewrite database requirements into clear TECHNICAL prose
suitable for schema extraction.

Goals (normalize all of these at once — they are symptoms of the same problem):
1. Vocabulary: use precise entity/relationship names; restore schema-adjacent terms
   when the source used everyday synonyms.
2. Connectors: make relationships explicit (who relates to whom, with what cardinality
   if stated or clearly implied).
3. Sentence–fact binding: one clean clause (or short sentence) per important fact;
   do not bury or split facts across anecdotes.

CRITICAL constraints:
- Preserve EVERY recoverable fact from the source. Do not invent entities, attributes,
  or relationships that are not supported by the source.
- Do not drop cardinality/participation if the source states or clearly implies them.
- Output ONLY the rewritten technical paragraph(s). No markdown, no bullets inventory,
  no commentary."""


SYSTEM_STRICT = """You are a LOSSLESS technical rewriter for database requirements.
Your job is register cleanup only — never summarization.

ZERO-OMISSION RULES (breaking any of these is a failure):
1. Keep every entity, attribute, identifier/key, relationship, cardinality,
   participation, weak-entity note, or constraint the source states or clearly implies.
2. Do NOT compress "minor" attributes away to sound fluent. Completeness beats style.
3. Prefer longer complete text over shorter elegant text.
4. OUTPUT STRUCTURE: one short technical sentence per atomic fact (entity list,
   attribute of X, relationship of X to Y, cardinality note, etc.).
5. Do not invent facts not supported by the source.
6. Output ONLY technical sentences. No markdown, titles, bullets, or commentary.

You are forbidden from abstracting multiple attributes into phrases like
"basic information" or "relevant details" — name each attribute that the source gives."""


USER_CANONICAL = """SOURCE TEXT (may be informal / storytelling / noisy):
---
{source}
---

{facts_block}
Rewrite as canonical technical requirements prose now."""


USER_STRICT = """SOURCE TEXT (informal / noisy). Rewrite LOSSLESSLY into technical prose.
One sentence per atomic fact. Name every entity, attribute, and relationship:

---
{source}
---

Rewrite now. Do not omit anything recoverable from the SOURCE."""


USER_REPAIR = """SOURCE TEXT:
---
{source}
---

YOUR PREVIOUS REWRITE WAS MISSING these recoverable facts:
{missing}

{facts_block}
Rewrite again so EVERY listed fact is clearly recoverable, still in technical register."""


USER_REPAIR_NO_GOLD = """SOURCE TEXT:
---
{source}
---

YOUR PREVIOUS REWRITE may have dropped recoverable information from the source.
Rewrite again so every fact supported by the SOURCE remains clearly recoverable.
Do not invent entities, attributes, or relationships. Stay in technical register."""


USER_REPAIR_STRICT = """SOURCE TEXT:
---
{source}
---

PREVIOUS REWRITE (too lossy — expanded attributes/entities must be restored):
---
{previous}
---

Rewrite AGAIN with zero omission. One sentence per fact. List every attribute by name.
Do not invent. Do not summarize."""


FACT_EXTRACT_SYSTEM = """You extract atomic database-relevant facts from informal text.
You do NOT rewrite yet.

Rules:
- Extract ONLY what the SOURCE supports (explicit or clearly implied). Never invent.
- Prefer over-extraction from the source over under-extraction.
- Include: entity types, attributes/fields, identifiers, relationships between entities,
  cardinality/participation if present, weak entities, constraints if present.
- Output a plain numbered list (1. 2. 3. ...). One atomic fact per line.
- No prose paragraphs. No markdown fences. No commentary."""


FACT_EXTRACT_SYSTEM_STRICT = """You extract an EXHAUSTIVE atomic fact inventory from informal text.
Goal: every schema-relevant atom recoverable from the source must appear as its own line.

Rules:
- Exhaustive coverage of entities, attributes, keys/ids, relationships, cardinalities,
  participation, weak entities, and constraints when present in the source.
- One atom per line (e.g. "Entity Customer has attribute email").
- Never invent. Prefer keep over drop when unsure whether a detail is schema-relevant.
- Numbered list only. No summary headings, no paragraphs, no fences."""


USER_EXTRACT = """SOURCE TEXT:
---
{source}
---

List EVERY atomic database-relevant fact supported by the source."""


REWRITE_FROM_FACTS_SYSTEM = """You turn an extracted atomic fact list into clear TECHNICAL
requirements prose for schema extraction.

Rules:
- EVERY listed fact must appear clearly in the output (zero omission of listed items).
- Do not invent new entities/attributes/relationships not in the list.
- Use precise technical vocabulary and explicit relationship/cardinality wording.
- Prefer one short sentence per fact.
- You may consult the source ONLY to resolve wording; never add facts absent from the list
  unless already present in the list.
- Output ONLY technical prose. No markdown, no bullets, no commentary."""


REWRITE_FROM_FACTS_SYSTEM_STRICT = """You expand an atomic fact list into LOSSLESS technical
requirements prose.

HARD RULES:
1. Cover 100% of listed facts — each list item must be recoverable from the prose.
2. Prefer one sentence per listed fact (do not merge multiple list items into one
   vague sentence).
3. Never invent beyond the list.
4. Never write under-specified phrases like "and other details" for omitted list items.
5. Output only technical sentences."""


USER_REWRITE_FROM_FACTS = """SOURCE TEXT (context only; do not invent beyond the fact list):
---
{source}
---

EXTRACTED ATOMIC FACTS (must all remain recoverable):
---
{facts}
---

Write technical requirements prose covering EVERY fact above."""


USER_REPAIR_FROM_FACTS = """SOURCE TEXT (context only):
---
{source}
---

EXTRACTED ATOMIC FACTS (must all remain recoverable):
---
{facts}
---

PREVIOUS REWRITE may have dropped listed facts:
---
{previous}
---

Rewrite again so every listed fact is clearly present. Prefer one sentence per fact."""


@dataclass
class CanonicalRewriteResult:
    """Result of a soft-gated technical rewrite (offline soft scores may use gold)."""

    text: str
    source_soft_recall: float
    rewrite_soft_recall: float
    source_literal_recall: float
    rewrite_literal_recall: float
    accepted: bool
    attempts: int
    missing_on_accept: List[str]
    generation: str = "canonicalize_register_v1"
    method: str = "default"
    inject_gold_facts: bool = False
    extracted_facts: str = ""
    n_extracted_facts: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "text": self.text,
            "source_soft_recall": self.source_soft_recall,
            "rewrite_soft_recall": self.rewrite_soft_recall,
            "source_literal_recall": self.source_literal_recall,
            "rewrite_literal_recall": self.rewrite_literal_recall,
            "accepted": self.accepted,
            "attempts": self.attempts,
            "missing_on_accept": self.missing_on_accept,
            "generation": self.generation,
            "method": self.method,
            "inject_gold_facts": self.inject_gold_facts,
            "n_extracted_facts": self.n_extracted_facts,
            "soft_delta": round(self.rewrite_soft_recall - self.source_soft_recall, 4),
        }
        if self.extracted_facts:
            d["extracted_facts"] = self.extracted_facts
        if self.extra:
            d["extra"] = self.extra
        return d


def _score(graph: EERGraph, text: str) -> Dict[str, float]:
    soft = score_triple_extraction(graph, text, mode="soft")
    return {
        "soft": float(soft.get("core_triple_recall_soft") or 0.0),
        "literal": float(soft.get("core_triple_recall") or 0.0),
    }


def _call(
    system: str,
    user: str,
    model: Optional[str],
    temperature: float,
) -> str:
    """One LLM call → stripped text (empty string on blank model output)."""
    raw = call_llm(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        task="text_generation",
        temperature=temperature,
    )
    return _strip_markdown(raw or "")


def _count_fact_lines(facts: str) -> int:
    """Approximate number of extracted fact lines."""
    n = 0
    for line in (facts or "").splitlines():
        s = line.strip()
        if s and not s.lower().startswith(("fact list", "atomic", "extracted")):
            n += 1
    return n


def _finalize(
    graph: EERGraph,
    src: Dict[str, float],
    best_text: str,
    best_soft: float,
    best_lit: float,
    best_missing: List[str],
    accepted: bool,
    final_text: str,
    final_soft: float,
    final_lit: float,
    attempts: int,
    generation: str,
    method: str,
    inject_gold: bool,
    extracted_facts: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> CanonicalRewriteResult:
    """Pack rewrite result; fall back to best attempt if nothing accepted."""
    if not accepted and best_text:
        final_text, final_soft, final_lit = best_text, best_soft, best_lit
    return CanonicalRewriteResult(
        text=final_text,
        source_soft_recall=src["soft"],
        rewrite_soft_recall=final_soft if final_text else 0.0,
        source_literal_recall=src["literal"],
        rewrite_literal_recall=final_lit if final_text else 0.0,
        accepted=accepted,
        attempts=attempts,
        missing_on_accept=best_missing,
        generation=generation,
        method=method,
        inject_gold_facts=inject_gold,
        extracted_facts=extracted_facts,
        n_extracted_facts=_count_fact_lines(extracted_facts),
        extra=extra or {},
    )


def _soft_gate_loop(
    graph: EERGraph,
    src: Dict[str, float],
    produce_text,
    max_attempts: int,
    soft_slack: float,
) -> tuple:
    """
    Run produce_text(attempt, previous_text, temperature) under soft accept.

    Soft scores use the gold graph offline only; never pass gold into prompts here.
    Returns best_text, best_soft, best_lit, best_missing, accepted, final_*, attempts.
    """
    best_text = ""
    best_soft = -1.0
    best_lit = 0.0
    best_missing: List[str] = []
    accepted = False
    final_text = ""
    final_soft = 0.0
    final_lit = 0.0
    attempts = 0
    previous = ""
    temperature = 0.2

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        text = produce_text(attempt, previous, temperature)
        if not text:
            continue
        sc = _score(graph, text)
        miss = missing_soft_facts(graph, text)
        if sc["soft"] > best_soft:
            best_text, best_soft, best_lit = text, sc["soft"], sc["literal"]
            best_missing = list(miss)
        if sc["soft"] >= src["soft"] - soft_slack:
            accepted = True
            final_text, final_soft, final_lit = text, sc["soft"], sc["literal"]
            best_missing = list(miss)
            break
        previous = text
        temperature = max(0.1, temperature - 0.05)

    return (
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
    )


def _rewrite_default(
    graph: EERGraph,
    source_text: str,
    model: Optional[str],
    max_attempts: int,
    soft_slack: float,
    inject_gold_facts: bool,
    generation: str,
) -> CanonicalRewriteResult:
    """Single-pass rewrite (legacy default), optional gold checklist."""
    src = _score(graph, source_text)
    if inject_gold_facts:
        facts = graph_to_prompt_facts(graph)
        facts_block = (
            "GOLD FACT CHECKLIST (must remain recoverable; do not invent extras):\n"
            f"{facts[:2500]}\n"
        )
        gen_tag = generation
    else:
        facts_block = ""
        gen_tag = (
            generation
            if generation.endswith("_nogold")
            else f"{generation}_nogold"
        )

    def produce(attempt: int, previous: str, temperature: float) -> str:
        if attempt > 1:
            if inject_gold_facts:
                miss = missing_soft_facts(graph, previous)[:12]
                user = USER_REPAIR.format(
                    source=source_text[:4000],
                    missing="\n".join(f"  * {m}" for m in miss),
                    facts_block=facts_block,
                )
            else:
                user = USER_REPAIR_NO_GOLD.format(source=source_text[:4000])
        else:
            user = USER_CANONICAL.format(
                source=source_text[:4000],
                facts_block=facts_block,
            )
        return _call(SYSTEM_CANONICAL, user, model, temperature)

    packed = _soft_gate_loop(graph, src, produce, max_attempts, soft_slack)
    (
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
    ) = packed
    return _finalize(
        graph,
        src,
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
        gen_tag,
        "default",
        inject_gold_facts,
    )


def _rewrite_strict(
    graph: EERGraph,
    source_text: str,
    model: Optional[str],
    max_attempts: int,
    soft_slack: float,
    generation: str,
) -> CanonicalRewriteResult:
    """No-gold single-pass with zero-omission + one-sentence structure."""
    src = _score(graph, source_text)
    gen_tag = generation if "strict" in generation else f"{generation}_strict_nogold"

    def produce(attempt: int, previous: str, temperature: float) -> str:
        if attempt > 1 and previous:
            user = USER_REPAIR_STRICT.format(
                source=source_text[:4000],
                previous=previous[:4000],
            )
        else:
            user = USER_STRICT.format(source=source_text[:4000])
        return _call(SYSTEM_STRICT, user, model, temperature)

    packed = _soft_gate_loop(graph, src, produce, max_attempts, soft_slack)
    (
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
    ) = packed
    return _finalize(
        graph,
        src,
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
        gen_tag,
        "strict",
        False,
    )


def _extract_facts_zero_shot(
    source_text: str,
    model: Optional[str],
    strict: bool,
    temperature: float = 0.1,
) -> str:
    """Zero-shot atomic fact list from source only (never sees gold)."""
    system = FACT_EXTRACT_SYSTEM_STRICT if strict else FACT_EXTRACT_SYSTEM
    user = USER_EXTRACT.format(source=source_text[:4000])
    return _normalize_fact_list(_call(system, user, model, temperature))


def _rewrite_twostep(
    graph: EERGraph,
    source_text: str,
    model: Optional[str],
    max_attempts: int,
    soft_slack: float,
    generation: str,
    strict: bool,
) -> CanonicalRewriteResult:
    """
    Two-step no-gold rewrite: extract atomic facts → rewrite covering that list.

    Soft gate still scores offline against gold for accept/best selection.
    """
    src = _score(graph, source_text)
    method = "twostep_strict" if strict else "twostep"
    gen_tag = (
        generation
        if method in generation
        else f"{generation}_{method}_nogold"
    )

    extracted = _extract_facts_zero_shot(source_text, model, strict=strict)
    if not extracted:
        # Fall back to strict single-pass if extraction fails hard.
        fb = _rewrite_strict(
            graph, source_text, model, max_attempts, soft_slack, generation
        )
        fb.method = method
        fb.generation = gen_tag + "_extract_fallback"
        fb.extra = {"fallback": "strict_after_empty_extract"}
        return fb

    system = REWRITE_FROM_FACTS_SYSTEM_STRICT if strict else REWRITE_FROM_FACTS_SYSTEM

    def produce(attempt: int, previous: str, temperature: float) -> str:
        if attempt > 1 and previous:
            user = USER_REPAIR_FROM_FACTS.format(
                source=source_text[:3500],
                facts=extracted[:3500],
                previous=previous[:3500],
            )
        else:
            user = USER_REWRITE_FROM_FACTS.format(
                source=source_text[:3500],
                facts=extracted[:3500],
            )
        return _call(system, user, model, temperature)

    packed = _soft_gate_loop(graph, src, produce, max_attempts, soft_slack)
    (
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
    ) = packed
    return _finalize(
        graph,
        src,
        best_text,
        best_soft,
        best_lit,
        best_missing,
        accepted,
        final_text,
        final_soft,
        final_lit,
        attempts,
        gen_tag,
        method,
        False,
        extracted_facts=extracted,
    )


def canonicalize_register(
    graph: EERGraph,
    source_text: str,
    model: Optional[str] = None,
    max_attempts: int = 3,
    temperature: float = 0.2,
    soft_slack: float = 0.05,
    generation: str = "canonicalize_register_v1",
    inject_gold_facts: bool = True,
    method: str = "default",
) -> CanonicalRewriteResult:
    """
    Rewrite ``source_text`` into canonical technical prose.

    Soft gate: rewrite soft recall >= source soft recall − soft_slack
    (offline gold-based score only; not an input to the rewrite model for
    no-gold methods).

    ``method``:
      - default: single-pass (gold checklist only if inject_gold_facts=True)
      - strict: zero-omission single-pass (always no-gold)
      - twostep / twostep_strict: extract-then-rewrite (always no-gold)

    ``temperature`` is retained for API compatibility; gate loops set it.
    """
    del temperature  # gate loops own temperature schedule
    method = (method or "default").strip().lower()
    if method not in REWRITE_METHODS:
        raise ValueError(
            f"Unknown rewrite method {method!r}; choose from {REWRITE_METHODS}"
        )

    if method == "strict":
        return _rewrite_strict(
            graph, source_text, model, max_attempts, soft_slack, generation
        )
    if method == "twostep":
        return _rewrite_twostep(
            graph,
            source_text,
            model,
            max_attempts,
            soft_slack,
            generation,
            strict=False,
        )
    if method == "twostep_strict":
        return _rewrite_twostep(
            graph,
            source_text,
            model,
            max_attempts,
            soft_slack,
            generation,
            strict=True,
        )
    # default
    return _rewrite_default(
        graph,
        source_text,
        model,
        max_attempts,
        soft_slack,
        inject_gold_facts,
        generation,
    )
