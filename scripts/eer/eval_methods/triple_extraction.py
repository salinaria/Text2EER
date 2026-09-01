"""
Challenge 1 — Triple extraction recall for diagram→text quality.

Decompose the gold diagram into (subject, relation, object) triples, then check
which triples are recoverable from the generated text via lightweight IE.

Modes:
  literal — normalized substring anchors (original behavior)
  soft    — entity/attr aliases + relation paraphrases + entity-pair edges
            without requiring the canonical relation verb (library example)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Set, Tuple

from ..ir import BinaryRelationship, EERGraph, ISARelationship
from ..semantic_match import _tokens, label_similarity


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


@dataclass(frozen=True)
class Triple:
    """Structural triple extracted from an EER graph."""

    subject: str
    relation: str
    object: str

    def canonical(self) -> Tuple[str, str, str]:
        return (_norm(self.subject), _norm(self.relation), _norm(self.object))


# Situational / paraphrase anchors for relation verbs (normed substrings).
RELATION_PARAPHRASES: Dict[str, Tuple[str, ...]] = {
    "buy": (
        "buy", "buys", "bought", "purchase", "get", "gets", "got",
        "pickup", "pick", "borrow", "borrows", "checkout", "order", "orders",
    ),
    "buys": (
        "buy", "buys", "bought", "purchase", "get", "gets", "got",
        "pickup", "pick", "borrow", "borrows", "checkout", "order", "orders",
    ),
    "purchase": ("buy", "buys", "purchase", "get", "order"),
    "sell": ("sell", "sells", "sold", "offer", "offers", "provide"),
    "own": ("own", "owns", "owned", "belong", "belongs", "have", "has"),
    "has": (
        "has", "have", "with", "include", "includes",
        "contain", "contains", "feature", "features",
    ),
    "include": ("include", "includes", "with", "contain", "contains", "have", "has"),
    "contain": ("contain", "contains", "include", "includes", "with", "hold", "holds"),
    "enroll": ("enroll", "enrolls", "register", "registers", "sign", "take", "takes", "attend"),
    "teach": ("teach", "teaches", "taught", "instruct", "instructs", "offer", "run"),
    "work": ("work", "works", "employ", "employs", "hire", "hires", "job", "staff"),
    "employ": ("employ", "employs", "hire", "hires", "work", "works", "staff"),
    "manage": ("manage", "manages", "oversee", "oversees", "run", "runs", "lead", "leads"),
    "assign": ("assign", "assigns", "give", "gives", "allocate", "allocated"),
    "book": ("book", "books", "reserve", "reserves", "schedule", "schedules"),
    "reserve": ("reserve", "reserves", "book", "books", "hold", "holds"),
    "register": ("register", "registers", "enroll", "sign", "signup"),
    "relatedto": ("related", "linked", "connect", "involve", "about", "for"),
    "involves": ("involve", "involves", "include", "with", "between", "link"),
    "isa": ("isa", "kindof", "typeof", "subtype", "subclass", "is", "are"),
    "belong": ("belong", "belongs", "partof", "in", "of", "under"),
    "write": ("write", "writes", "wrote", "author", "authored", "compose"),
    "author": ("author", "authors", "write", "writes", "wrote"),
    "read": ("read", "reads", "browse", "look", "view"),
    "attend": ("attend", "attends", "go", "goes", "show", "present"),
    "locate": ("locate", "located", "at", "in", "where", "place"),
    "located": ("locate", "located", "at", "in", "where", "place"),
}


def graph_to_triples(graph: EERGraph) -> List[Triple]:
    """Break an EER graph into evaluation triples."""
    triples: List[Triple] = []

    for name, ent in graph.entities.items():
        triples.append(Triple(name, "is_entity", "ENTITY"))
        for attr in ent.attributes:
            triples.append(Triple(name, "has_attribute", attr.name))
        for pk in ent.primary_keys:
            triples.append(Triple(name, "has_key", pk))
        if ent.weak:
            triples.append(Triple(name, "is_weak", "true"))

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            for ent in rel.entities:
                triples.append(Triple(rel.name, "involves", ent))
            for i, ent in enumerate(rel.entities):
                if i < len(rel.cardinality):
                    triples.append(Triple(rel.name, f"card_{ent}", rel.cardinality[i]))
            if len(rel.entities) == 2:
                a, b = rel.entities
                triples.append(Triple(a, rel.name or "related_to", b))
        elif isinstance(rel, ISARelationship):
            for sub in rel.subclasses:
                triples.append(Triple(sub, "isa", rel.superclass))

    return triples


def _token_present(text_norm: str, token: str) -> bool:
    t = _norm(token)
    return len(t) >= 2 and t in text_norm


def _label_variants(label: str) -> Set[str]:
    """Generate searchable variants of an entity/attr label."""
    variants: Set[str] = set()
    raw = (label or "").strip()
    if not raw:
        return variants
    variants.add(_norm(raw))
    toks = _tokens(raw)
    if toks:
        variants.add("".join(toks))
        variants.add(" ".join(toks))
        if len(toks[-1]) >= 3:
            variants.add(toks[-1])
        if len(toks) >= 2 and len(toks[0]) >= 3:
            variants.add(toks[0])
    return {v for v in variants if len(_norm(v)) >= 2}


def _anchor_in_text(label: str, text: str, text_norm: str, soft: bool) -> bool:
    """True if label (or soft variant) appears in text."""
    if _token_present(text_norm, label):
        return True
    if not soft:
        return False
    text_soft = re.sub(r"[^a-z0-9]+", " ", text.lower())
    text_toks = set(re.findall(r"[a-z0-9]+", text_soft))
    for var in _label_variants(label):
        vn = _norm(var)
        if len(vn) >= 2 and vn in text_norm:
            return True
        for tok in _tokens(var):
            if len(tok) >= 4 and tok in text_toks:
                return True
            if len(tok) >= 3 and tok in text_toks and label_similarity(tok, label) >= 0.55:
                return True
    head_toks = _tokens(label)
    if head_toks:
        head = head_toks[-1]
        if len(head) >= 4:
            for tt in text_toks:
                if len(tt) >= 4 and label_similarity(head, tt) >= 0.72:
                    return True
    return False


def _relation_ok(relation: str, text_norm: str, soft: bool) -> bool:
    """True if relation verb or a paraphrase appears in text."""
    if relation in ("involves", "related_to", "relatedto"):
        return True
    if _token_present(text_norm, relation):
        return True
    if not soft:
        return False
    key = _norm(relation)
    for canon, syns in RELATION_PARAPHRASES.items():
        if key == _norm(canon) or key in {_norm(s) for s in syns}:
            if any(s in text_norm for s in syns if len(s) >= 3):
                return True
            if _norm(canon) in text_norm:
                return True
    stem = key[: max(4, min(6, len(key)))]
    if len(stem) >= 4 and stem in text_norm:
        return True
    return False


def triple_mentioned_in_text(triple: Triple, text: str, soft: bool = False) -> bool:
    """
    IE check: a triple is present if subject/object (and relation when needed)
    anchors appear in the text. Soft mode allows paraphrases and entity-pair
    edges without the canonical relation verb.
    """
    text_norm = _norm(text)
    subj_ok = _anchor_in_text(triple.subject, text, text_norm, soft)
    obj_ok = _anchor_in_text(triple.object, text, text_norm, soft)

    if triple.object.upper() in {"ENTITY", "TRUE", "FALSE"}:
        return subj_ok

    if triple.relation == "has_attribute":
        return subj_ok and obj_ok
    if triple.relation == "has_key":
        return subj_ok and (
            obj_ok
            or _token_present(text_norm, "key")
            or _token_present(text_norm, "id")
            or (
                soft
                and (
                    _token_present(text_norm, "identify")
                    or _token_present(text_norm, "unique")
                )
            )
        )
    if triple.relation == "isa":
        return subj_ok and obj_ok
    if triple.relation.startswith("card_"):
        card = triple.object.upper()
        card_words = {
            "1": ("one", "single", "exactlyone", "atmostone"),
            "N": ("many", "multiple", "several", "numerous", "lots"),
            "M": ("many", "multiple", "several", "lots"),
        }
        words = card_words.get(card, ())
        # Soft: once the relationship side is mentioned, cardinality is often implicit.
        if soft and subj_ok:
            return True
        return subj_ok and (any(w in text_norm for w in words) or obj_ok)

    if triple.relation == "involves":
        if soft:
            return obj_ok
        return subj_ok and obj_ok

    # Binary edge (A, Rel, B): soft allows both entities without canonical verb
    rel_ok = _relation_ok(triple.relation, text_norm, soft)
    if soft and subj_ok and obj_ok:
        return True
    return subj_ok and obj_ok and rel_ok


def _core_triples(triples: Sequence[Triple]) -> List[Triple]:
    """Business triples used for coverage gates (exclude keys)."""
    return [t for t in triples if t.relation not in ("has_key",)]


def score_triple_extraction(
    gold: EERGraph,
    text: str,
    mode: str = "literal",
) -> Dict[str, Any]:
    """
    Measure how many gold triples are recoverable from text (recall-oriented).

    mode:
      literal — substring anchors only (backward compatible primary fields)
      soft    — paraphrases + entity-pair edges; also fills literal diagnostics
      both    — same as soft (literal + soft fields populated)
    """
    if mode not in ("literal", "soft", "both"):
        mode = "literal"

    triples = graph_to_triples(gold)
    if not triples:
        return {
            "method": "triple_extraction",
            "mode": mode,
            "triple_recall": 1.0,
            "core_triple_recall": 1.0,
            "core_triple_recall_soft": 1.0,
            "n_triples": 0,
            "details": [],
        }

    want_soft = mode in ("soft", "both")
    core = _core_triples(triples)
    details: List[Dict[str, Any]] = []
    lit_hits = soft_hits = 0
    lit_core = soft_core = 0
    by_rel_lit: Dict[str, List[bool]] = {}
    by_rel_soft: Dict[str, List[bool]] = {}

    for t in triples:
        lit = triple_mentioned_in_text(t, text, soft=False)
        soft_ok = triple_mentioned_in_text(t, text, soft=True) if want_soft else lit
        lit_hits += int(lit)
        soft_hits += int(soft_ok)
        kind = t.relation if not t.relation.startswith("card_") else "cardinality"
        by_rel_lit.setdefault(kind, []).append(lit)
        by_rel_soft.setdefault(kind, []).append(soft_ok)
        details.append(
            {
                "subject": t.subject,
                "relation": t.relation,
                "object": t.object,
                "present": soft_ok if want_soft else lit,
                "present_literal": lit,
                "present_soft": soft_ok,
            }
        )

    for t in core:
        if triple_mentioned_in_text(t, text, soft=False):
            lit_core += 1
        if want_soft and triple_mentioned_in_text(t, text, soft=True):
            soft_core += 1
    if not want_soft:
        soft_core = lit_core

    n = len(triples)
    n_core = len(core) or 1
    primary_soft = want_soft
    per_src = by_rel_soft if primary_soft else by_rel_lit
    per_kind = {
        k: round(sum(vs) / len(vs), 4) if vs else 0.0 for k, vs in per_src.items()
    }

    return {
        "method": "triple_extraction",
        "mode": mode,
        "triple_recall": round((soft_hits if primary_soft else lit_hits) / n, 4),
        "core_triple_recall": round(lit_core / n_core, 4),
        "core_triple_recall_soft": round(soft_core / n_core, 4),
        "triple_recall_literal": round(lit_hits / n, 4),
        "triple_recall_soft": round(soft_hits / n, 4),
        "n_triples": n,
        "n_hits": soft_hits if primary_soft else lit_hits,
        "n_core": len(core),
        "per_relation_recall": per_kind,
        "details": details,
    }


def missing_soft_facts(gold: EERGraph, text: str, limit: int = 12) -> List[str]:
    """
    Human-readable list of core facts missing under soft matching.
    Used in repair prompts for the paraphrase coverage gate.
    """
    scored = score_triple_extraction(gold, text, mode="soft")
    missing: List[str] = []
    for d in scored.get("details") or []:
        if d.get("relation") == "has_key":
            continue
        if d.get("present_soft"):
            continue
        missing.append(f"{d['subject']} — {d['relation']} — {d['object']}")
        if len(missing) >= limit:
            break
    return missing
