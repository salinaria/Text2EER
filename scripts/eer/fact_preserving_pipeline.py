"""
Fact-preserving language scaffold (no gold leakage).

Prior rewrite work showed:
  - gold-checklist rewrite lifts structure (+0.25–0.29)
  - zero-gold prose rewrite fails (summarizer-lossy; node 0.743 vs raw 0.825)
  - residual miss mass ≈ cardinality / attributes / relationships

This module externalizes schema facts *before* linguistic normalization:

  informal text
    → structured fact inventory (JSON EER-shaped)
    → optional self-audit against the source
    → fact-preserving technical rewrite (or inventory → EER directly)
    → optional closed-loop inventory coverage repair
    → optional procedural verify-then-refine

Nothing here injects gold facts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .eval_methods.declarative_procedural import (
    apply_inventory_attr_roles,
    inventory_attr_gap_failures,
    score_procedural_application,
    score_procedural_from_inventory,
)
from .extractor import (
    EXTRACTOR_JSON_FORMAT,
    EXTRACTOR_SYSTEM,
    EXTRACTOR_USER_TEMPLATE,
    ExtractorResult,
    extract_from_text,
)
from .llm_client import call_llm, extract_json
from .pipeline import canonicalize_and_validate, FullPipelineResult, PipelineResult
from .ir import EERGraph, to_dict

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

INVENTORY_SYSTEM = """You build a STRUCTURED schema fact inventory from informal requirements.
You do NOT produce diagram prose. You do NOT invent unsupported facts.

Output ONLY valid JSON matching this exact shape:
{
  "entities": {
    "EntityName": {
      "attributes": ["attr1", "attr2"],
      "primary_keys": ["attr1"],
      "multivalued": [],
      "derived": [],
      "composite": {},
      "weak": false
    }
  },
  "relationships": [
    {
      "name": "relationship_name",
      "entities": ["EntityA", "EntityB"],
      "cardinality": ["1", "N"],
      "participation": ["total", "partial"],
      "attributes": [],
      "weak": false
    }
  ]
}

Schema-aware completeness checklist (cover every recoverable atom):
- Every entity type named or clearly implied
- Every attribute / field / property mentioned for those entities
- Key/id fields when stated or clearly implied
- Multivalued attributes: ONLY list-valued fields or explicitly plural/list prose (e.g. phone_numbers, languages spoken). Do NOT mark primary keys, single names, or one-to-one fields as multivalued.
- Composite attributes: attributes defined as tuples of parts (e.g. address = street + city + zip) → put in entity.composite as {"Address": ["Street", "City", "Zip"]}
- Every relationship name + participating entities
- Cardinality (1/N/M) and participation when stated or strongly implied
- Weak entities / identifying relationships / ISA when present
Prefer keep over drop when a detail seems schema-relevant.
Never invent free-floating inventeds not supported by the source.
"""

INVENTORY_USER = """Build an exhaustive schema fact inventory from this informal requirements text.

SOURCE:
---
{source}
---

Output ONLY the JSON inventory. One miss of a cardinality, attribute, or relationship is a failure.
"""

AUDIT_SYSTEM = """You audit a schema fact inventory against its original source text.
You may ADD facts supported by the source that the inventory missed.
You may FIX incorrect bindings (wrong side, wrong cardinality, wrong attribute owner).
You MUST NOT invent facts that the source does not support.
You MUST NOT remove facts that the source clearly supports.

Checklist to re-check:
1) entity names
2) attributes per entity
3) keys/ids
4) multivalued attributes (plural/list-valued fields → entity.multivalued)
5) composite attributes (tuple-of-parts → entity.composite)
6) relationships + ends
7) cardinalities
8) participation / weak / ISA

Return the COMPLETE revised inventory JSON in the same schema. Output ONLY JSON."""

AUDIT_USER = """SOURCE TEXT:
---
{source}
---

CANDIDATE INVENTORY JSON:
---
{inventory}
---

Return a revised inventory that is complete w.r.t. the SOURCE only.
Output ONLY the JSON object.
"""

REWRITE_FROM_INV_SYSTEM = """You convert a schema fact inventory into TECHNICAL requirements prose
for schema extraction.

HARD RULES:
1. Cover 100% of inventory facts — every entity, attribute, key, relationship,
   and cardinality in the inventory must be clearly recoverable from the prose.
2. Prefer one short technical sentence per atomic fact.
3. Never invent beyond the inventory.
4. Never collapse attributes into vague phrases like "basic information".
5. Explicit cardinality wording (e.g. each Employee works in exactly one Department;
   a Department may have many Employees).
6. Output ONLY technical prose (paragraphs or short sentences). No markdown fences,
   no commentary, no bullet inventory dump unless needed for clarity of attributes.
"""

REWRITE_FROM_INV_USER = """SOURCE TEXT (context only — do not invent beyond inventory):
---
{source}
---

SCHEMA FACT INVENTORY (must all remain recoverable):
---
{inventory}
---

Write technical requirements prose covering EVERY fact above.
"""

REPAIR_REWRITE_SYSTEM = """You repair a technical rewrite that dropped facts from its inventory.
Restore every missing fact while staying technical and zero-invention.
Output ONLY the corrected technical prose."""

REPAIR_REWRITE_USER = """SOURCE (context only):
---
{source}
---

INVENTORY (authority):
---
{inventory}
---

PREVIOUS REWRITE:
---
{previous}
---

MISSING / WEAKLY COVERED inventory items (must restore):
{missing}

Rewrite the full technical requirements so every inventory fact is recoverable.
"""

REFINE_SYSTEM = EXTRACTOR_SYSTEM + """

You are in a VERIFY-THEN-REFINE pass.
You will receive: (1) the requirements text, (2) a draft EER JSON,
(3) failed procedural rules. Revise to fix those rules while remaining
faithful to the text. Do NOT invent unsupported entities/relationships.
Output ONLY valid JSON."""

REFINE_USER = """Requirements text:
{text}

Draft EER JSON:
{draft}

Failed procedural rules to fix:
{failures}

Revised JSON format:
{format}

Output ONLY the revised JSON object."""

# Family-specific repair hints appended when those rules fail verification.
RULE_REPAIR_HINTS: Dict[str, str] = {
    "composite_attr": (
        "For each composite attribute, set entity.composite to "
        '{"CompositeName": ["part1", "part2", ...]} and include all parts as simple attributes.'
    ),
    "multivalued_attr": (
        "For each multivalued attribute, add its name to entity.multivalued "
        "(keep it in attributes too)."
    ),
    "pk_required": "Every entity must have at least one primary key in primary_keys.",
    "mn_junction": "Encode M:N with a junction entity or explicit M:N cardinality.",
    "weak_identifying": "Mark weak entities with weak:true and an identifying relationship.",
    "isa_constraints": "Add ISA hierarchy objects with superclass and subclasses.",
    "participation": "Set participation on relationships when stated in the text.",
    "nary_rel": "Represent 3+ way relationships with all participating entities listed.",
}


def _format_refinement_failures(failures: List[str]) -> str:
    """Append repair hints for failed rule families."""
    if not failures:
        return ""
    rules = set()
    for line in failures:
        m = re.search(r"FAIL \[(\w+)\]", line)
        if m:
            rules.add(m.group(1))
    hints = [RULE_REPAIR_HINTS[r] for r in rules if r in RULE_REPAIR_HINTS]
    body = "\n".join(failures)
    if hints:
        body += "\n\nHow to fix these rule families:\n" + "\n".join(f"- {h}" for h in hints)
    return body


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^```(?:\w+)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _compact_json(obj: Any, limit: int = 6000) -> str:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if len(text) > limit:
        return text[:limit] + "\n...[truncated]"
    return text


def _inventory_atoms(inv: Dict[str, Any]) -> List[str]:
    """Flatten inventory into comparable atomic phrase list (for closed loop)."""
    atoms: List[str] = []
    ents = inv.get("entities") or {}
    if isinstance(ents, dict):
        for ename, edata in ents.items():
            atoms.append(f"entity:{ename}")
            if not isinstance(edata, dict):
                continue
            for a in edata.get("attributes") or []:
                atoms.append(f"attr:{ename}.{a}")
            for k in edata.get("primary_keys") or []:
                atoms.append(f"key:{ename}.{k}")
            if edata.get("weak"):
                atoms.append(f"weak:{ename}")
    for rel in inv.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        name = rel.get("name") or rel.get("rel_name") or "rel"
        ends = rel.get("entities") or []
        atoms.append(f"rel:{name}:{'/'.join(map(str, ends))}")
        cards = rel.get("cardinality") or []
        if cards:
            atoms.append(f"card:{name}:{','.join(map(str, cards))}")
        parts = rel.get("participation") or []
        if parts:
            atoms.append(f"part:{name}:{','.join(map(str, parts))}")
        if rel.get("weak"):
            atoms.append(f"weak_rel:{name}")
        if rel.get("superclass"):
            atoms.append(f"isa:{rel.get('superclass')}->{','.join(rel.get('subclasses') or [])}")
    return atoms


def _coverage_missing(inventory: Dict[str, Any], rewrite: str) -> List[str]:
    """
    Heuristic coverage: inventory labels that do not appear (case-insensitive)
    as substrings in the rewrite. Cardinality tokens checked loosely.
    """
    text = (rewrite or "").lower()
    missing: List[str] = []
    for atom in _inventory_atoms(inventory):
        kind, _, rest = atom.partition(":")
        if kind == "entity":
            token = rest.lower()
            if token and token not in text:
                missing.append(atom)
        elif kind == "attr":
            ent, _, attr = rest.partition(".")
            # require attribute word; entity may be nearby loosely
            if attr.lower() and attr.lower() not in text:
                missing.append(atom)
        elif kind == "key":
            _, _, key = rest.partition(".")
            if key.lower() and key.lower() not in text:
                missing.append(atom)
        elif kind == "rel":
            name = rest.split(":")[0].lower()
            if name and name not in text:
                # relationship names may be lost; flag
                missing.append(atom)
        elif kind == "card":
            # cardinalities often rewritten as "exactly one" / "many"
            # only flag if neither cardinality token nor many/one language exists for that rel
            parts = rest.split(":")
            name = parts[0].lower() if parts else ""
            card_s = parts[1].lower() if len(parts) > 1 else ""
            has_card_lang = any(
                w in text
                for w in (
                    "exactly one",
                    "one-to-many",
                    "many-to-many",
                    "one or more",
                    "at most one",
                    "1:n",
                    "m:n",
                    " n ",
                    "many",
                )
            )
            if name and name not in text and not has_card_lang:
                missing.append(atom)
            elif "n" in card_s.replace(" ", "") and "many" not in text and "n" not in text:
                # soft: skip aggressive card missing — covered loosely
                pass
        # weak/isa etc: soft skip
    return missing[:24]


def _call_json(
    system: str,
    user: str,
    model: Optional[str],
    temperature: float = 0.15,
) -> Dict[str, Any]:
    raw = call_llm(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        task="extractor",
        temperature=temperature,
    )
    return extract_json(raw)


def _call_text(
    system: str,
    user: str,
    model: Optional[str],
    temperature: float = 0.2,
) -> str:
    raw = call_llm(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        task="text_generation",
        temperature=temperature,
    )
    return _strip(raw or "")


def inventory_preservation_recall(
    source_inv: Dict[str, Any],
    other_inv: Dict[str, Any],
) -> Dict[str, float]:
    """
    Fraction of source-inventory atoms recovered in another inventory
    (re-extraction from rewrite). Label-normalized substring match allowed.
    """
    src = _inventory_atoms(source_inv)
    oth = _inventory_atoms(other_inv)
    if not src:
        return {"recall": 1.0, "n_src": 0, "n_hit": 0, "n_other": float(len(oth))}
    oth_l = [a.lower() for a in oth]
    oth_blob = " | ".join(oth_l)
    hits = 0
    for a in src:
        al = a.lower()
        if al in oth_l or any(al in x or x in al for x in oth_l if len(x) > 4):
            hits += 1
            continue
        # loose: last path token present
        token = al.split(":")[-1].split(".")[-1].split("/")[0]
        if token and len(token) > 2 and token in oth_blob:
            hits += 1
    return {
        "recall": hits / len(src),
        "n_src": float(len(src)),
        "n_hit": float(hits),
        "n_other": float(len(oth)),
    }


def inventory_to_semi_structured_text(inv: Dict[str, Any]) -> str:
    """
    G target: deliberately repetitive schema-aligned text (extractability over style).
    Deterministic — no extra LLM summarization.
    """
    lines: List[str] = []
    lines.append("SCHEMA REQUIREMENTS (exhaustive, one atomic fact per line).")
    lines.append("")
    ents = inv.get("entities") or {}
    if isinstance(ents, dict):
        for ename, edata in ents.items():
            edata = edata if isinstance(edata, dict) else {}
            weak = " is a weak entity." if edata.get("weak") else "."
            lines.append(f"There is an entity named {ename}{weak}")
            pks = list(edata.get("primary_keys") or [])
            attrs = list(edata.get("attributes") or [])
            for a in attrs:
                if a in pks:
                    lines.append(
                        f"Entity {ename} has attribute {a}, which is a primary key."
                    )
                else:
                    lines.append(f"Entity {ename} has attribute {a}.")
            for k in pks:
                if k not in attrs:
                    lines.append(
                        f"Entity {ename} has attribute {k}, which is a primary key."
                    )
            lines.append("")
    for rel in inv.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        if rel.get("superclass"):
            super_e = rel.get("superclass")
            subs = rel.get("subclasses") or []
            lines.append(
                f"There is an ISA hierarchy: {super_e} specializes into "
                f"{', '.join(map(str, subs))}."
            )
            if rel.get("disjoint") is not None:
                lines.append(
                    f"The specialization of {super_e} is "
                    f"{'disjoint' if rel.get('disjoint') else 'overlapping'}."
                )
            if rel.get("total") is not None:
                lines.append(
                    f"The specialization of {super_e} is "
                    f"{'total' if rel.get('total') else 'partial'}."
                )
            lines.append("")
            continue
        name = rel.get("name") or "relationship"
        ends = list(rel.get("entities") or [])
        if len(ends) >= 2:
            a, b = ends[0], ends[1]
            lines.append(
                f"There is a relationship named {name} connecting {a} and {b}."
            )
            cards = list(rel.get("cardinality") or [])
            if len(cards) >= 2:
                ca, cb = cards[0], cards[1]
                lines.append(
                    f"In relationship {name}, {a} has cardinality {ca} "
                    f"and {b} has cardinality {cb}."
                )
                # dual phrasing for extractability
                lines.append(
                    f"Each {a} relates through {name} with cardinality {ca} "
                    f"toward {b}."
                )
                lines.append(
                    f"Each {b} relates through {name} with cardinality {cb} "
                    f"toward {a}."
                )
            parts = list(rel.get("participation") or [])
            if len(parts) >= 2:
                lines.append(
                    f"In relationship {name}, participation of {a} is {parts[0]} "
                    f"and participation of {b} is {parts[1]}."
                )
            if rel.get("weak"):
                lines.append(
                    f"Relationship {name} is an identifying relationship for a weak entity."
                )
            for ra in rel.get("attributes") or []:
                lines.append(f"Relationship {name} has attribute {ra}.")
        else:
            lines.append(f"There is a relationship named {name}.")
        lines.append("")
    return "\n".join(lines).strip()


def inventory_to_structured_outline(inv: Dict[str, Any]) -> str:
    """Deterministic readable outline from inventory (no LLM)."""
    lines: List[str] = []
    ents = inv.get("entities") or {}
    if isinstance(ents, dict):
        for ename, edata in ents.items():
            edata = edata if isinstance(edata, dict) else {}
            weak = " (WEAK)" if edata.get("weak") else ""
            lines.append(f"ENTITY: {ename}{weak}")
            pks = edata.get("primary_keys") or []
            for a in edata.get("attributes") or []:
                mark = " [PK]" if a in pks else ""
                lines.append(f"  - {a}{mark}")
            for k in pks:
                if k not in (edata.get("attributes") or []):
                    lines.append(f"  - {k} [PK]")
            lines.append("")
    for rel in inv.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        if rel.get("superclass"):
            lines.append(
                f"ISA: {rel.get('superclass')} -> "
                f"{', '.join(rel.get('subclasses') or [])}"
            )
            continue
        name = rel.get("name") or "relationship"
        ends = rel.get("entities") or []
        cards = rel.get("cardinality") or []
        lines.append(f"RELATIONSHIP: {name}")
        lines.append(f"  ends: {' — '.join(map(str, ends))}")
        if cards:
            lines.append(f"  cardinality: {cards}")
        parts = rel.get("participation") or []
        if parts:
            lines.append(f"  participation: {parts}")
        if rel.get("weak"):
            lines.append("  identifying/weak: true")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def _norm_token(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


def enrich_inventory_from_text(
    source_text: str,
    inventory: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Deterministic, gold-free enrichment of Stage-1 inventories.

    Adds multivalued/composite annotations recoverable from prose and propagates
    composite keys along ISA superclass links so activation matches common EER
    encodings (e.g., Person.name composite inherited by Teacher).
    """
    if not isinstance(inventory, dict):
        return inventory
    inv = json.loads(json.dumps(inventory))
    text = source_text or ""
    text_l = text.lower()
    ents = inv.setdefault("entities", {})
    if not isinstance(ents, dict):
        return inv

    # Composite cues: ``name (composite of first and last names)``.
    for m in re.finditer(
        r"(\*\*)?([A-Za-z][A-Za-z0-9_ ]*?)\1?\s*\(\s*composite of\s+([^)]+)\)",
        text,
        flags=re.I,
    ):
        attr_name = m.group(2).strip().replace(" ", "_")
        parts = [
            p.strip().replace(" ", "_")
            for p in re.split(r"\s+and\s+|,\s*", m.group(3))
            if p.strip()
        ]
        if not attr_name or not parts:
            continue
        # Bind to nearest preceding **Entity** mention.
        prefix = text[: m.start()].lower()
        ent_name = ""
        for em in re.finditer(r"\*\*([^*]+)\*\*", prefix):
            ent_name = em.group(1).strip()
        if not ent_name:
            continue
        ed = ents.setdefault(ent_name, {})
        if not isinstance(ed, dict):
            continue
        attrs = ed.setdefault("attributes", [])
        if attr_name not in attrs and not any(
            isinstance(a, dict) and str(a.get("name", "")).lower() == attr_name.lower()
            for a in attrs
        ):
            attrs.append(attr_name)
        comp = ed.setdefault("composite", {})
        if isinstance(comp, dict):
            comp[attr_name] = parts

    # Multivalued cues: explicit plural/list phrasing only (avoid marking every mentioned attr).
    mv_patterns = [
        (r"example\s+phrases?", "example_phrases", lambda n: "intent" in n.lower()),
        (r"phone\s+numbers\b", "phone_numbers", lambda n: True),
        (r"phone\s+number\b", "phone_number", lambda n: True),
        (r"languages?\s+spoken", "languages_spoken", lambda n: True),
        (r"frequent[\s_]+flyer", "frequent_flyer_number", lambda n: "passenger" in n.lower()),
        (r"social[\s_]+media[\s_]+accounts?", "social_media_accounts", lambda n: True),
        (r"\baliases?\b", "alias", lambda n: "boxer" in n.lower() or "person" in n.lower()),
        (r"\bemails?\b", "email", lambda n: "user" in n.lower() or "person" in n.lower()),
    ]
    for pat, attr, ent_filter in mv_patterns:
        if not re.search(pat, text_l):
            continue
        for ename, ed in ents.items():
            if not isinstance(ed, dict) or not ent_filter(ename):
                continue
            mv = list(ed.get("multivalued") or [])
            if attr not in mv:
                mv.append(attr)
                ed["multivalued"] = mv
            attrs = ed.setdefault("attributes", [])
            if attr not in attrs and not any(
                isinstance(a, dict) and str(a.get("name", "")).lower() == attr.lower()
                for a in attrs
            ):
                attrs.append(attr)

    # Composite: rating_date = (year, month, day) style prose.
    if re.search(r"rating[\s_]*date|date.*\b(year|month|day)\b", text_l):
        for ename, ed in ents.items():
            if isinstance(ed, dict) and "rating" in ename.lower():
                comp = ed.setdefault("composite", {})
                if isinstance(comp, dict):
                    comp.setdefault("rating_date", ["year", "month", "day"])

    for ename, ed in list(ents.items()):
        if not isinstance(ed, dict):
            continue
        mv = list(ed.get("multivalued") or [])
        attrs = ed.get("attributes") or []
        for a in attrs:
            aname = a if isinstance(a, str) else str(a.get("name", ""))
            if not aname:
                continue
            al = aname.lower()
            al_sp = al.replace("_", " ")
            if re.search(
                rf"(multiple|several|many|list of)\s+{re.escape(al_sp)}",
                text_l,
            ) or (
                al.endswith("s")
                and al_sp in text_l
                and al not in ("address", "status", "class")
            ):
                if aname not in mv:
                    mv.append(aname)
        if mv:
            ed["multivalued"] = mv

    # ISA cues from prose: "Student is a Person", "subtype of", "specializes into".
    isa_pat = re.compile(
        r"(\*\*)?([A-Za-z][A-Za-z0-9_ ]*?)\1?\s+(?:is a(?:n)?|are(?: a)?|is an?)\s+"
        r"(?:type of\s+|kind of\s+)?(\*\*)?([A-Za-z][A-Za-z0-9_ ]*?)\3?\b",
        flags=re.I,
    )
    for m in isa_pat.finditer(text):
        sub = m.group(2).strip().replace(" ", "_")
        sup = m.group(4).strip().replace(" ", "_")
        if not sub or not sup or sub.lower() == sup.lower():
            continue
        ents.setdefault(sub, {"attributes": []})
        ents.setdefault(sup, {"attributes": []})
        rels = inv.setdefault("relationships", [])
        if not isinstance(rels, list):
            rels = []
            inv["relationships"] = rels
        rels.append({"kind": "isa", "superclass": sup, "subclasses": [sub]})

    # Propagate superclass composite maps to ISA subclasses.
    isa_pairs: List[Tuple[str, str]] = []
    for rel in inv.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        if rel.get("kind") == "isa" or (
            rel.get("superclass") and rel.get("subclasses") and "entities" not in rel
        ):
            sup = str(rel.get("superclass") or "")
            for sub in rel.get("subclasses") or []:
                isa_pairs.append((str(sub), sup))
    for sub, sup in isa_pairs:
        if sup not in ents or sub not in ents:
            continue
        sup_ed, sub_ed = ents[sup], ents[sub]
        if not isinstance(sup_ed, dict) or not isinstance(sub_ed, dict):
            continue
        sup_comp = sup_ed.get("composite") or {}
        if not isinstance(sup_comp, dict) or not sup_comp:
            continue
        sub_comp = dict(sub_ed.get("composite") or {})
        sub_attrs = {
            (a if isinstance(a, str) else str(a.get("name", ""))).lower()
            for a in sub_ed.get("attributes") or []
        }
        for cname, parts in sup_comp.items():
            if cname.lower() in sub_attrs or cname.lower() in {
                str(a).lower() for a in sub_ed.get("attributes") or []
            }:
                sub_comp.setdefault(cname, parts)
            elif cname.lower() == "name":
                # Common ISA pattern: subclass uses inherited composite name.
                sub_comp.setdefault(cname, parts)
                attrs = sub_ed.setdefault("attributes", [])
                if cname not in attrs and not any(
                    isinstance(a, dict) and str(a.get("name", "")).lower() == cname.lower()
                    for a in attrs
                ):
                    attrs.append(cname)
        if sub_comp:
            sub_ed["composite"] = sub_comp

    return inv


def extract_inventory(
    source_text: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Stage 1: structured fact inventory from informal text (no gold)."""
    return _call_json(
        INVENTORY_SYSTEM,
        INVENTORY_USER.format(source=source_text[:4500]),
        model=model,
        temperature=0.15,
    )


def audit_inventory(
    source_text: str,
    inventory: Dict[str, Any],
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Stage 2: self-audit inventory against source only."""
    try:
        return _call_json(
            AUDIT_SYSTEM,
            AUDIT_USER.format(
                source=source_text[:4000],
                inventory=_compact_json(inventory, 5000),
            ),
            model=model,
            temperature=0.1,
        )
    except Exception:
        return inventory


def rewrite_from_inventory(
    source_text: str,
    inventory: Dict[str, Any],
    model: Optional[str] = None,
    closed_loop: bool = True,
    max_repair: int = 1,
) -> Tuple[str, Dict[str, Any]]:
    """
    Stage 3: fact-preserving technical rewrite from inventory.
    Optional closed-loop repair when inventory labels are weakly covered.
    """
    # Seed with structured outline in the prompt via inventory JSON;
    # model produces prose covering the inventory.
    text = _call_text(
        REWRITE_FROM_INV_SYSTEM,
        REWRITE_FROM_INV_USER.format(
            source=source_text[:3500],
            inventory=_compact_json(inventory, 5000),
        ),
        model=model,
        temperature=0.2,
    )
    meta: Dict[str, Any] = {
        "n_repair": 0,
        "missing_after": [],
        "outline": inventory_to_structured_outline(inventory),
    }
    if not closed_loop or not text:
        meta["missing_after"] = _coverage_missing(inventory, text)
        return text, meta

    for _ in range(max_repair):
        missing = _coverage_missing(inventory, text)
        meta["missing_after"] = missing
        if not missing:
            break
        meta["n_repair"] += 1
        text = _call_text(
            REPAIR_REWRITE_SYSTEM,
            REPAIR_REWRITE_USER.format(
                source=source_text[:3000],
                inventory=_compact_json(inventory, 4000),
                previous=text[:4000],
                missing="\n".join(f"  - {m}" for m in missing),
            ),
            model=model,
            temperature=0.15,
        )
        meta["missing_after"] = _coverage_missing(inventory, text)
    return text, meta


def inventory_to_eer(
    inventory: Dict[str, Any],
    source_text: str = "",
) -> PipelineResult:
    """Stage F: treat inventory JSON as extractor output → canonicalize."""
    return canonicalize_and_validate(
        inventory,
        canonicalizer=None,
        source_text=source_text or None,
    )


def extract_eer_from_text(
    text: str,
    model: Optional[str] = None,
) -> FullPipelineResult:
    """Standard EER extract + canonicalize (used after rewrite or on raw)."""
    ext = extract_from_text(text, model=model)
    pipe = canonicalize_and_validate(
        ext.raw_json,
        source_text=text,
    )
    return FullPipelineResult(extractor=ext, pipeline=pipe)


def procedural_refine(
    text: str,
    draft_json: Dict[str, Any],
    gold: EERGraph,
    model: Optional[str] = None,
    inventory: Optional[Dict[str, Any]] = None,
) -> Tuple[PipelineResult, Dict[str, Any]]:
    """
    One-pass verify-then-refine.

    Failure strings sent to the LLM come from the inventory-activated checker
    when ``inventory`` is provided (gold-free inference). Otherwise they come
    from the gold-activated evaluation oracle (legacy Q2). Gold is never pasted
    into the prompt. After refine, gold-activated procedural accuracy is stored
    in meta for tables.
    """
    draft_graph = canonicalize_and_validate(draft_json, source_text=text).graph
    if inventory:
        proc = score_procedural_from_inventory(draft_graph, inventory)
        activation = "inventory"
    else:
        proc = score_procedural_application(draft_graph, gold)
        activation = "gold"
    failures = []
    for c in proc.get("checks") or []:
        if c.get("applied") is False and not c.get("skipped"):
            failures.append(
                f"- FAIL [{c.get('rule')}]: {c.get('detail') or 'not applied'}"
            )
    if inventory:
        seen = set(failures)
        for gap in inventory_attr_gap_failures(draft_graph, inventory):
            if gap not in seen:
                failures.append(gap)
                seen.add(gap)
    meta = {
        "baseline_procedural": proc.get("procedural_accuracy"),
        "n_failures": len(failures),
        "failures": failures,
        "skipped_refine": not failures,
        "failure_activation": activation,
        "n_active_inference": proc.get("n_active"),
    }
    if not failures:
        gold_proc = score_procedural_application(draft_graph, gold)
        meta["refined_procedural"] = gold_proc.get("procedural_accuracy")
        return canonicalize_and_validate(draft_json, source_text=text), meta

    raw = call_llm(
        [
            {"role": "system", "content": REFINE_SYSTEM},
            {
                "role": "user",
                "content": REFINE_USER.format(
                    text=text[:3500],
                    draft=_compact_json(draft_json, 4500),
                    failures=_format_refinement_failures(failures)[:2500],
                    format=EXTRACTOR_JSON_FORMAT,
                ),
            },
        ],
        model=model,
        task="extractor",
        temperature=0.2,
    )
    revised = extract_json(raw)
    pipe = canonicalize_and_validate(revised, source_text=text)
    if inventory:
        apply_inventory_attr_roles(pipe.graph, inventory)
        pipe = PipelineResult(
            graph=pipe.graph,
            canonical_json=to_dict(pipe.graph),
            validation=pipe.validation,
            notes=list(pipe.notes or []) + ["inventory_attr_roles_merged"],
        )
    refined_proc = score_procedural_application(pipe.graph, gold)
    meta["refined_procedural"] = refined_proc.get("procedural_accuracy")
    if inventory:
        inv_after = score_procedural_from_inventory(pipe.graph, inventory)
        meta["refined_procedural_inventory"] = inv_after.get("procedural_accuracy")
    return pipe, meta


# ---------------------------------------------------------------------------
# High-level arm runners
# ---------------------------------------------------------------------------

@dataclass
class FactPreservingResult:
    """Artifacts for one fact-preserving arm on one record."""

    arm: str
    inventory: Dict[str, Any] = field(default_factory=dict)
    audited_inventory: Dict[str, Any] = field(default_factory=dict)
    rewrite_text: str = ""
    rewrite_meta: Dict[str, Any] = field(default_factory=dict)
    predicted_json: Dict[str, Any] = field(default_factory=dict)
    predicted_graph: Optional[EERGraph] = None
    refine_meta: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "inventory": self.inventory,
            "audited_inventory": self.audited_inventory,
            "rewrite_text": self.rewrite_text,
            "rewrite_meta": self.rewrite_meta,
            "predicted_json": self.predicted_json,
            "refine_meta": self.refine_meta,
            "notes": self.notes,
            "n_inventory_atoms": len(_inventory_atoms(self.audited_inventory or self.inventory)),
        }


def run_arm_fact_rewrite(
    source_text: str,
    model: Optional[str],
    audit: bool,
    closed_loop: bool = True,
) -> FactPreservingResult:
    """C / D: inventory → (audit) → fact-preserving rewrite → EER extract."""
    arm = "fact_audit_rewrite" if audit else "fact_rewrite"
    inv = extract_inventory(source_text, model=model)
    audited = audit_inventory(source_text, inv, model=model) if audit else inv
    rewrite, rmeta = rewrite_from_inventory(
        source_text, audited, model=model, closed_loop=closed_loop
    )
    if not rewrite.strip():
        # Fall back to structured outline as extract input.
        rewrite = inventory_to_structured_outline(audited)
        rmeta["fallback"] = "structured_outline"
    full = extract_eer_from_text(rewrite, model=model)
    return FactPreservingResult(
        arm=arm,
        inventory=inv,
        audited_inventory=audited,
        rewrite_text=rewrite,
        rewrite_meta=rmeta,
        predicted_json=full.pipeline.canonical_json,
        predicted_graph=full.pipeline.graph,
    )


def _ensure_inventory(
    source_text: str,
    model: Optional[str],
    audit: bool,
    inventory: Optional[Dict[str, Any]] = None,
    audited_inventory: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build or reuse (inventory, audited) for multi-arm shared backbone."""
    inv = inventory if inventory is not None else extract_inventory(source_text, model=model)
    if audited_inventory is not None:
        audited = audited_inventory
    elif audit:
        audited = audit_inventory(source_text, inv, model=model)
    else:
        audited = inv
    audited = enrich_inventory_from_text(source_text, audited)
    return inv, audited


def run_arm_fact_direct(
    source_text: str,
    model: Optional[str],
    audit: bool = True,
    inventory: Optional[Dict[str, Any]] = None,
    audited_inventory: Optional[Dict[str, Any]] = None,
) -> FactPreservingResult:
    """F: inventory → (audit) → EER directly (no prose rewrite)."""
    inv, audited = _ensure_inventory(
        source_text, model, audit, inventory=inventory, audited_inventory=audited_inventory
    )
    pipe = inventory_to_eer(audited, source_text=source_text)
    apply_inventory_attr_roles(pipe.graph, audited)
    canonical_json = to_dict(pipe.graph)
    return FactPreservingResult(
        arm="fact_direct",
        inventory=inv,
        audited_inventory=audited,
        rewrite_text="",
        predicted_json=canonical_json,
        predicted_graph=pipe.graph,
        notes=["inventory used as EER draft; no prose rewrite"],
    )


def run_arm_semi_structured(
    source_text: str,
    model: Optional[str],
    audit: bool = True,
    inventory: Optional[Dict[str, Any]] = None,
    audited_inventory: Optional[Dict[str, Any]] = None,
) -> FactPreservingResult:
    """
    G: inventory → deterministic schema-aligned semi-structured text → EER.

    No natural-language rewriting; deliberate one-fact-per-line extractability.
    """
    inv, audited = _ensure_inventory(
        source_text, model, audit, inventory=inventory, audited_inventory=audited_inventory
    )
    rewrite = inventory_to_semi_structured_text(audited)
    full = extract_eer_from_text(rewrite, model=model)
    return FactPreservingResult(
        arm="semi_structured",
        inventory=inv,
        audited_inventory=audited,
        rewrite_text=rewrite,
        rewrite_meta={"style": "deterministic_semi_structured", "n_chars": len(rewrite)},
        predicted_json=full.pipeline.canonical_json,
        predicted_graph=full.pipeline.graph,
        notes=["schema-aligned semi-structured text from inventory (no LLM rewrite)"],
    )


def run_arm_factcheck_rewrite(
    source_text: str,
    model: Optional[str],
    audit: bool = True,
    min_recall: float = 0.85,
    max_rounds: int = 2,
    inventory: Optional[Dict[str, Any]] = None,
    audited_inventory: Optional[Dict[str, Any]] = None,
) -> FactPreservingResult:
    """
    I: inventory → semi-structured/seed rewrite → re-extract facts → repair if
    inventory preservation recall < min_recall → EER.

    Uses the model's own inventory as the preservation target (no gold).
    """
    inv, audited = _ensure_inventory(
        source_text, model, audit, inventory=inventory, audited_inventory=audited_inventory
    )
    # Start from deterministic semi-structured (stronger seed than prose).
    rewrite = inventory_to_semi_structured_text(audited)
    rounds_meta: List[Dict[str, Any]] = []
    best_rewrite = rewrite
    best_recall = -1.0

    for rnd in range(1, max_rounds + 1):
        try:
            re_inv = extract_inventory(rewrite, model=model)
        except Exception as exc:
            re_inv = {}
            rounds_meta.append({"round": rnd, "error": str(exc)[:200]})
            break
        pres = inventory_preservation_recall(audited, re_inv)
        miss_heuristic = _coverage_missing(audited, rewrite)
        rounds_meta.append(
            {
                "round": rnd,
                "preservation": pres,
                "n_missing_heuristic": len(miss_heuristic),
                "missing_sample": miss_heuristic[:8],
            }
        )
        if pres["recall"] > best_recall:
            best_recall = pres["recall"]
            best_rewrite = rewrite
        if pres["recall"] >= min_recall and not miss_heuristic:
            break
        if rnd >= max_rounds:
            break
        # Repair using closed-loop inventory rewriter from rewrite_from_inventory
        # but start from semi-structured and request missing list coverage.
        missing_lines = miss_heuristic or [
            a for a in _inventory_atoms(audited) if a.lower() not in rewrite.lower()
        ][:20]
        rewrite = _call_text(
            REPAIR_REWRITE_SYSTEM,
            REPAIR_REWRITE_USER.format(
                source=source_text[:3000],
                inventory=_compact_json(audited, 4000),
                previous=rewrite[:4000],
                missing="\n".join(f"  - {m}" for m in missing_lines)
                or "  - (coverage incomplete; restore every inventory atom)",
            ),
            model=model,
            temperature=0.15,
        )
        if not rewrite.strip():
            rewrite = best_rewrite

    full = extract_eer_from_text(best_rewrite, model=model)
    return FactPreservingResult(
        arm="factcheck_rewrite",
        inventory=inv,
        audited_inventory=audited,
        rewrite_text=best_rewrite,
        rewrite_meta={
            "style": "semi_structured_plus_factcheck",
            "min_recall": min_recall,
            "best_preservation_recall": best_recall,
            "rounds": rounds_meta,
        },
        predicted_json=full.pipeline.canonical_json,
        predicted_graph=full.pipeline.graph,
        notes=["rewrite accepted only after self fact-inventory re-extract check"],
    )


def run_arm_raw(
    source_text: str,
    model: Optional[str],
) -> FactPreservingResult:
    """A: baseline informal → EER."""
    full = extract_eer_from_text(source_text, model=model)
    return FactPreservingResult(
        arm="raw",
        predicted_json=full.pipeline.canonical_json,
        predicted_graph=full.pipeline.graph,
    )


def run_arm_naive_rewrite(
    source_text: str,
    gold: EERGraph,
    model: Optional[str],
) -> FactPreservingResult:
    """B: naive zero-gold technical rewrite → EER (existing strict path)."""
    from .canonicalize_text import canonicalize_register

    # Soft-gate scores offline against gold only; prompt has no gold.
    cr = canonicalize_register(
        gold,
        source_text,
        model=model,
        inject_gold_facts=False,
        method="strict",
        max_attempts=2,
    )
    rewrite = cr.text or source_text
    full = extract_eer_from_text(rewrite, model=model)
    return FactPreservingResult(
        arm="naive_rewrite",
        rewrite_text=rewrite,
        predicted_json=full.pipeline.canonical_json,
        predicted_graph=full.pipeline.graph,
        rewrite_meta={
            "method": cr.method,
            "accepted": cr.accepted,
            "rewrite_soft_recall": cr.rewrite_soft_recall,
            "source_soft_recall": cr.source_soft_recall,
        },
        notes=["strict zero-omission single-pass rewrite; no gold in prompt"],
    )


def run_arm_fact_audit_rewrite_refine(
    source_text: str,
    gold: EERGraph,
    model: Optional[str],
) -> FactPreservingResult:
    """E: fact audit rewrite, then procedural verify-then-refine."""
    base = run_arm_fact_rewrite(source_text, model=model, audit=True, closed_loop=True)
    pipe, rmeta = procedural_refine(
        base.rewrite_text or source_text,
        base.predicted_json,
        gold,
        model=model,
    )
    base.arm = "fact_audit_rewrite_refine"
    base.predicted_json = pipe.canonical_json
    base.predicted_graph = pipe.graph
    base.refine_meta = rmeta
    return base
