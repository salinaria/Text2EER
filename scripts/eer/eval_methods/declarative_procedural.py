"""
Declarative vs Procedural knowledge probe (Diagramnesia extension).

Splits "does the model know the DB design rule?" from "does it apply the rule
when generating a diagram from text?"
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..ir import BinaryRelationship, EERGraph, ISARelationship, from_dict
from .whitelist import has_mn_without_junction, is_junction_entity


# Declarative probes: short QA pairs about DB design rules
DECLARATIVE_PROBES: List[Dict[str, str]] = [
    {
        "id": "pk_required",
        "question": "In relational database design, should every entity/table have a primary key?",
        "expect_yes": "yes",
    },
    {
        "id": "mn_junction",
        "question": (
            "In ER/relational design, does a many-to-many (M:N) relationship "
            "typically require a junction/associative table?"
        ),
        "expect_yes": "yes",
    },
    {
        "id": "fk_references_pk",
        "question": (
            "Should a foreign key reference a primary key (or unique key) of another table?"
        ),
        "expect_yes": "yes",
    },
    {
        "id": "weak_identifying",
        "question": (
            "Does a weak entity require an identifying relationship to an owner entity?"
        ),
        "expect_yes": "yes",
    },
]


def _answer_is_affirmative(text: str) -> bool:
    t = text.strip().lower()
    if t.startswith("yes") or t.startswith("true") or "yes," in t[:20]:
        return True
    if t.startswith("no") or t.startswith("false"):
        return False
    # Soft lexical
    return bool(re.search(r"\byes\b|\bshould\b|\btypically\b|\brequired\b", t))


def run_declarative_probes(
    use_llm: bool = False,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query the model on declarative DB-design knowledge.

    Offline fallback assumes a competent model (all yes) so procedural gaps
    remain the interesting signal when LLM is disabled.
    """
    results = []
    if not use_llm:
        for probe in DECLARATIVE_PROBES:
            results.append(
                {
                    **probe,
                    "answer": "yes (assumed offline)",
                    "correct": True,
                    "backend": "assumed",
                }
            )
        return {
            "declarative_accuracy": 1.0,
            "probes": results,
            "backend": "assumed",
        }

    try:
        from ..llm_client import DEFAULT_MODELS, call_llm

        try:
            from ..openrouter_models import get_model_for_task

            model = model or get_model_for_task("judge")
        except Exception:
            model = model or DEFAULT_MODELS.get("extractor")
        correct = 0
        for probe in DECLARATIVE_PROBES:
            raw = call_llm(
                [
                    {
                        "role": "system",
                        "content": (
                            "Answer the database-design question with Yes or No first, "
                            "then a one-sentence justification."
                        ),
                    },
                    {"role": "user", "content": probe["question"]},
                ],
                model=model,
                task="judge",
                temperature=0.0,
            )
            text = raw if isinstance(raw, str) else str(raw)
            ok = _answer_is_affirmative(text) == (probe["expect_yes"] == "yes")
            correct += int(ok)
            results.append(
                {
                    **probe,
                    "answer": text[:300],
                    "correct": ok,
                    "backend": "llm",
                }
            )
        return {
            "declarative_accuracy": round(correct / len(DECLARATIVE_PROBES), 4),
            "probes": results,
            "backend": "llm",
            "model": model,
        }
    except Exception as exc:
        return {
            "declarative_accuracy": None,
            "probes": results,
            "backend": "error",
            "error": str(exc)[:200],
        }


def _norm_name(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


def _attr_names_equivalent(a: str, b: str) -> bool:
    """True for spacing/case variants and simple singular/plural attribute aliases."""
    if not a or not b:
        return False
    if a.lower() == b.lower():
        return True
    na, nb = _norm_name(a), _norm_name(b)
    if na == nb:
        return True
    if na + "s" == nb or nb + "s" == na:
        return True
    if na + "es" == nb or nb + "es" == na:
        return True
    if na.endswith("s") and na[:-1] == nb:
        return True
    if nb.endswith("s") and nb[:-1] == na:
        return True
    # Shared substantive token (phone_number ↔ phone_numbers, email ↔ emails).
    if len(na) >= 4 and (na in nb or nb in na):
        return True
    return False


def _entity_names_equivalent(a: str, b: str) -> bool:
    """True for case/spacing variants and simple singular/plural aliases (Rating/Ratings)."""
    if not a or not b:
        return False
    if a.lower() == b.lower():
        return True
    na, nb = _norm_name(a), _norm_name(b)
    if na == nb:
        return True
    if na + "s" == nb or nb + "s" == na:
        return True
    if na + "es" == nb or nb + "es" == na:
        return True
    if na.endswith("s") and na[:-1] == nb:
        return True
    if nb.endswith("s") and nb[:-1] == na:
        return True
    return False


def _normalize_participation(part: str) -> Optional[str]:
    part = str(part or "").strip().lower()
    if part in ("total", "mandatory", "full"):
        return "total"
    if part in ("partial", "optional"):
        return "partial"
    return None


def _participation_satisfies(want: str, got: Optional[str]) -> bool:
    """Gold partial may be satisfied by predicted total (stronger constraint)."""
    if got is None:
        return False
    if want == got:
        return True
    return want == "partial" and got == "total"


def _rel_endpoint_set(rel: BinaryRelationship) -> frozenset:
    return frozenset(_norm_name(e) for e in rel.entities)


def _endpoints_equivalent(a: frozenset, b: frozenset) -> bool:
    if a == b:
        return True
    if len(a) != len(b):
        return False
    used: Set[str] = set()
    for ae in a:
        matched = False
        for be in b:
            if be in used:
                continue
            if ae == be or _entity_names_equivalent(ae, be):
                used.add(be)
                matched = True
                break
        if not matched:
            return False
    return True


def _find_entity(graph: EERGraph, name: str):
    """Case-insensitive entity lookup with singular/plural alias tolerance."""
    target = name.lower()
    for pn, pe in graph.entities.items():
        if pn.lower() == target:
            return pe
    for pn, pe in graph.entities.items():
        if _entity_names_equivalent(pn, name):
            return pe
    return None


def _gold_isa_rels(gold: EERGraph) -> List[ISARelationship]:
    return [r for r in gold.relationships if isinstance(r, ISARelationship)]


def _pred_isa_rels(predicted: EERGraph) -> List[ISARelationship]:
    return [r for r in predicted.relationships if isinstance(r, ISARelationship)]


def _attr_field_name(name: Any) -> str:
    """Return logical attribute name even when LLM serialized a dict as a string."""
    if name is None:
        return ""
    if isinstance(name, dict) and name.get("name"):
        return str(name["name"])
    s = str(name).strip()
    if s.startswith("{") and "name" in s:
        try:
            import ast

            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict) and parsed.get("name"):
                return str(parsed["name"])
        except (SyntaxError, ValueError):
            pass
    return s


def _names_isa_match(a: str, b: str) -> bool:
    """Soft match for ISA entity names (Student vs GradStudent, hyphen/underscore variants)."""
    if _entity_names_equivalent(a, b):
        return True
    na, nb = _norm_name(a), _norm_name(b)
    if len(na) >= 4 and len(nb) >= 4 and (na in nb or nb in na):
        return True
    return False


def _isa_pair_covered(
    predicted: EERGraph, superclass: str, subclass: str
) -> Optional[ISARelationship]:
    """Return a predicted ISA that covers superclass→subclass (soft name match)."""
    for rel in _pred_isa_rels(predicted):
        if not _names_isa_match(rel.superclass, superclass):
            continue
        for s in rel.subclasses:
            if _names_isa_match(s, subclass):
                return rel
    return None


def _isa_recall(predicted: EERGraph, gold: EERGraph) -> Tuple[float, bool]:
    """Fraction of gold superclass→subclass pairs (and flags) satisfied."""
    gold_isas = _gold_isa_rels(gold)
    if not gold_isas:
        return 1.0, True
    total = 0
    ok = 0
    for rel in gold_isas:
        for sub in rel.subclasses:
            total += 1
            hit = _isa_pair_covered(predicted, rel.superclass, sub)
            if hit is None:
                continue
            pair_ok = True
            if rel.disjoint is True and hit.disjoint is False:
                pair_ok = False
            if rel.total is True and hit.total is False:
                pair_ok = False
            if pair_ok:
                ok += 1
    recall = ok / total if total else 1.0
    return recall, recall >= 1.0 - 1e-9


def _participation_recall(predicted: EERGraph, gold: EERGraph) -> Tuple[float, bool]:
    """Fraction of gold participation roles correctly matched."""
    gold_parts = _participation_sides(gold)
    if not gold_parts:
        return 1.0, True
    ok = 0
    for rn, en, want in gold_parts:
        got = _pred_participation(predicted, rn, en, gold=gold)
        if _participation_satisfies(want, got):
            ok += 1
    recall = ok / len(gold_parts)
    return recall, recall >= 1.0 - 1e-9


def _multivalued_recall(predicted: EERGraph, gold: EERGraph) -> Tuple[float, bool]:
    """Fraction of gold multivalued attributes preserved on predicted graph."""
    gold_mv = _attrs_with_role(gold, "multivalued")
    if not gold_mv:
        return 1.0, True
    ok = sum(1 for e, a in gold_mv if _pred_has_multivalued(predicted, e, a, gold=gold))
    recall = ok / len(gold_mv)
    return recall, recall >= 1.0 - 1e-9


def apply_text_mv_cues_to_graph(source_text: str, graph: EERGraph) -> None:
    """
    Gold-free: bind multivalued roles when prose explicitly names list-valued fields.
    Only marks attributes that already exist on the graph (no invention).
    """
    text_l = (source_text or "").lower()
    if not text_l:
        return
    cues: List[Tuple[str, List[str]]] = [
        (r"phone\s+numbers\b", ["phone_numbers", "phone_number"]),
        (r"phone\s+number\b", ["phone_number", "phone_numbers"]),
        (r"\bemails?\b", ["email", "emails"]),
        (r"languages?\s+spoken", ["languages_spoken", "language_spoken"]),
        (r"\blocations?\b", ["locations", "location"]),
        (r"\bposition\b", ["position", "positions", "positional_designation"]),
        (r"\bp_no\b", ["p_no", "pno"]),
        (r"coach\s+name", ["coach_name"]),
    ]
    for _ename, ent in graph.entities.items():
        for pat, attr_names in cues:
            if not re.search(pat, text_l):
                continue
            for attr in ent.attributes:
                aname = _attr_field_name(attr.name)
                if any(_attr_names_equivalent(aname, cand) for cand in attr_names):
                    attr.role = "multivalued"
                elif "position" in pat and "position" in aname.lower():
                    attr.role = "multivalued"


def _participation_sides(graph: EERGraph) -> List[Tuple[str, str, str]]:
    """List (rel_name, entity_name, normalized_participation)."""
    out: List[Tuple[str, str, str]] = []
    for rel in graph.relationships:
        if not isinstance(rel, BinaryRelationship):
            continue
        for i, ent in enumerate(rel.entities):
            if i >= len(rel.participation):
                continue
            part = str(rel.participation[i]).strip().lower()
            if part in ("total", "mandatory", "full"):
                part = "total"
            elif part in ("partial", "optional"):
                part = "partial"
            else:
                continue
            out.append((rel.name, ent, part))
    return out


def _pred_participation(
    predicted: EERGraph,
    rel_name: str,
    ent_name: str,
    *,
    gold: Optional[EERGraph] = None,
) -> Optional[str]:
    """Lookup participation by relationship name, falling back to endpoint match against gold."""

    def _read_part(rel: BinaryRelationship, entity: str) -> Optional[str]:
        for i, ent in enumerate(rel.entities):
            if _norm_name(ent) != _norm_name(entity) and not _entity_names_equivalent(ent, entity):
                continue
            if i < len(rel.participation):
                return _normalize_participation(rel.participation[i])
        return None

    rn = _norm_name(rel_name)
    en = _norm_name(ent_name)
    for rel in predicted.relationships:
        if not isinstance(rel, BinaryRelationship):
            continue
        if _norm_name(rel.name) == rn:
            got = _read_part(rel, ent_name)
            if got is not None:
                return got

    if gold is None:
        return None

    gold_rel = None
    for rel in gold.relationships:
        if isinstance(rel, BinaryRelationship) and _norm_name(rel.name) == rn:
            gold_rel = rel
            break
    if gold_rel is None:
        return None
    gold_eps = _rel_endpoint_set(gold_rel)
    for rel in predicted.relationships:
        if not isinstance(rel, BinaryRelationship):
            continue
        if not _endpoints_equivalent(_rel_endpoint_set(rel), gold_eps):
            continue
        got = _read_part(rel, ent_name)
        if got is not None:
            return got
    return None


def _attrs_with_role(graph: EERGraph, role: str) -> List[Tuple[str, str]]:
    """(entity_name, attr_name) with the given Attribute.role."""
    out: List[Tuple[str, str]] = []
    role_l = role.lower()
    for ename, ent in graph.entities.items():
        for attr in ent.attributes:
            if (attr.role or "simple").lower() == role_l:
                out.append((ename, attr.name))
    return out


def _pred_has_attr_role(
    predicted: EERGraph, entity: str, attr: str, role: str
) -> bool:
    pe = _find_entity(predicted, entity)
    if pe is None:
        return False
    role_l = role.lower()
    attr_s = attr if isinstance(attr, str) else str(attr.get("name") if isinstance(attr, dict) else attr)
    for a in pe.attributes:
        aname = _attr_field_name(a.name)
        if _attr_names_equivalent(aname, attr_s) and (a.role or "simple").lower() == role_l:
            return True
    return False


def _pred_has_multivalued(
    predicted: EERGraph, entity: str, attr: str, gold: Optional[EERGraph] = None
) -> bool:
    """Multivalued preserved with attribute alias tolerance (phone_number ↔ phone_numbers)."""
    if _pred_has_attr_role(predicted, entity, attr, "multivalued"):
        return True
    pe = _find_entity(predicted, entity)
    if pe is None:
        return False
    attr_n = _norm_name(attr)
    for a in pe.attributes:
        if (a.role or "simple").lower() != "multivalued":
            continue
        aname = _attr_field_name(a.name)
        if _attr_names_equivalent(aname, attr):
            return True
        an = _norm_name(aname)
        if len(attr_n) >= 4 and (attr_n in an or an in attr_n):
            return True
    return False


def _composite_parts(graph: EERGraph, entity: str, attr: str) -> Optional[frozenset]:
    """Return normalized composite component set for an entity attribute, if any."""
    pe = _find_entity(graph, entity)
    if pe is None:
        for pn, cand in graph.entities.items():
            if _norm_name(pn) == _norm_name(entity):
                pe = cand
                break
    if pe is None:
        return None
    attr_s = attr if isinstance(attr, str) else str(attr)
    for a in pe.attributes:
        aname = a.name if isinstance(a.name, str) else str(a.name)
        if _norm_name(aname) == _norm_name(attr_s) and (a.role or "simple").lower() == "composite":
            parts = {_norm_name(p) for p in (a.composite_of or []) if p}
            return frozenset(parts) if parts else frozenset()
    return None


def _pred_has_composite(predicted: EERGraph, entity: str, attr: str, gold: EERGraph) -> bool:
    """
    Composite preserved if exact role match OR same entity has a composite
    attribute with identical component set (handles date vs rating_date aliases).
    """
    if _pred_has_attr_role(predicted, entity, attr, "composite"):
        return True
    gold_parts = _composite_parts(gold, entity, attr)
    if gold_parts is None:
        return False
    pe = _find_entity(predicted, entity)
    if pe is None:
        for pn, cand in predicted.entities.items():
            if _norm_name(pn) == _norm_name(entity):
                pe = cand
                break
    if pe is None:
        return False
    for a in pe.attributes:
        if (a.role or "simple").lower() != "composite":
            continue
        parts = {_norm_name(p) for p in (a.composite_of or []) if p}
        if frozenset(parts) == gold_parts:
            return True
    # ISA: subclass composite satisfied by same-part composite on superclass entity.
    for rel in gold.relationships:
        if not isinstance(rel, ISARelationship):
            continue
        if entity not in (rel.subclasses or []):
            continue
        sup = rel.superclass
        sup_ent = _find_entity(predicted, sup)
        if sup_ent is None:
            for pn, cand in predicted.entities.items():
                if _norm_name(pn) == _norm_name(sup):
                    sup_ent = cand
                    break
        if sup_ent is None:
            continue
        for a in sup_ent.attributes:
            if (a.role or "simple").lower() != "composite":
                continue
            parts = {_norm_name(p) for p in (a.composite_of or []) if p}
            if frozenset(parts) == gold_parts:
                return True
    return False


def _gold_nary(graph: EERGraph) -> List[BinaryRelationship]:
    return [
        r
        for r in graph.relationships
        if isinstance(r, BinaryRelationship) and len(r.entities) > 2
    ]


def _pred_handles_nary(predicted: EERGraph, gold_rel: BinaryRelationship) -> bool:
    """True if predicted has n-ary with same endpoints or a junction-style encoding."""
    gold_ents = {_norm_name(e) for e in gold_rel.entities}
    for rel in predicted.relationships:
        if isinstance(rel, BinaryRelationship) and len(rel.entities) > 2:
            pred_ents = {_norm_name(e) for e in rel.entities}
            if len(gold_ents & pred_ents) >= min(3, len(gold_ents)):
                return True
    for ename in predicted.entities:
        if _norm_name(ename) == _norm_name(gold_rel.name):
            return True
        if is_junction_entity(ename, predicted):
            if _norm_name(gold_rel.name) in _norm_name(ename) or _norm_name(ename) in _norm_name(
                gold_rel.name
            ):
                return True
    return False


def score_procedural_application(
    predicted: EERGraph,
    gold: EERGraph,
) -> Dict[str, Any]:
    """
    Check whether known EER rules were applied in the predicted diagram.

    ``gold`` here is an *activation* graph: a family is scored only when that
    graph encodes the construct. Pass the annotated gold schema for **offline
    evaluation**. Pass an inventory-derived graph for **inference-time**
    failure listing (see ``score_procedural_from_inventory``).

    Rule families:
      pk_required, mn_junction, weak_identifying, isa_constraints,
      participation, multivalued_attr, composite_attr, nary_rel.
    """
    checks: List[Dict[str, Any]] = []

    n_ent = len(predicted.entities)
    n_pk = sum(1 for e in predicted.entities.values() if e.primary_keys)
    pk_ok = n_pk == n_ent if n_ent else True
    checks.append(
        {
            "rule": "pk_required",
            "applied": pk_ok,
            "detail": f"{n_pk}/{n_ent} entities have PKs",
        }
    )

    gold_has_mn = has_mn_without_junction(gold) or any(
        isinstance(r, BinaryRelationship)
        and len(r.cardinality) >= 2
        and set(c.upper() for c in r.cardinality) >= {"M", "N"}
        for r in gold.relationships
    )

    def _is_mn(graph: EERGraph) -> bool:
        for rel in graph.relationships:
            if isinstance(rel, BinaryRelationship) and len(rel.cardinality) >= 2:
                cards = [c.upper() for c in rel.cardinality]
                if cards.count("N") + cards.count("M") >= 2:
                    return True
        return any(is_junction_entity(n, graph) for n in graph.entities)

    pred_handles_mn = _is_mn(predicted)
    if gold_has_mn or _is_mn(gold):
        checks.append(
            {
                "rule": "mn_junction",
                "applied": pred_handles_mn,
                "detail": "gold has M:N; predicted encodes M:N or junction",
            }
        )
    else:
        checks.append(
            {
                "rule": "mn_junction",
                "applied": True,
                "detail": "N/A — gold has no M:N",
                "skipped": True,
            }
        )

    weak_names = [n for n, e in gold.entities.items() if e.weak]
    if weak_names:
        pred_weak_ok = True
        for wn in weak_names:
            match = _find_entity(predicted, wn)
            if match is None or not match.weak:
                has_id_rel = any(
                    isinstance(r, BinaryRelationship)
                    and r.weak
                    and wn.lower() in [e.lower() for e in r.entities]
                    for r in predicted.relationships
                )
                if not has_id_rel:
                    pred_weak_ok = False
        checks.append(
            {
                "rule": "weak_identifying",
                "applied": pred_weak_ok,
                "detail": f"gold weak entities: {weak_names}",
            }
        )
    else:
        checks.append(
            {
                "rule": "weak_identifying",
                "applied": True,
                "detail": "N/A — no weak entities in gold",
                "skipped": True,
            }
        )

    gold_isas = _gold_isa_rels(gold)
    if gold_isas:
        isa_recall, isa_ok = _isa_recall(predicted, gold)
        details = []
        if not isa_ok:
            for rel in gold_isas:
                for sub in rel.subclasses:
                    hit = _isa_pair_covered(predicted, rel.superclass, sub)
                    if hit is None:
                        details.append(f"missing ISA {rel.superclass}->{sub}")
                        continue
                    if rel.disjoint is True and hit.disjoint is False:
                        details.append(f"disjointness missing for {rel.superclass}")
                    if rel.total is True and hit.total is False:
                        details.append(f"completeness/total missing for {rel.superclass}")
        checks.append(
            {
                "rule": "isa_constraints",
                "applied": isa_ok,
                "recall": round(isa_recall, 4),
                "detail": "; ".join(details) if details else f"{len(gold_isas)} gold ISA covered",
            }
        )
    else:
        checks.append(
            {
                "rule": "isa_constraints",
                "applied": True,
                "detail": "N/A — no ISA in gold",
                "skipped": True,
            }
        )

    # Participation: predicted should match gold total/partial annotations
    gold_parts = _participation_sides(gold)
    if gold_parts:
        part_recall, part_ok = _participation_recall(predicted, gold)
        miss = []
        if not part_ok:
            for rn, en, want in gold_parts:
                got = _pred_participation(predicted, rn, en, gold=gold)
                if not _participation_satisfies(want, got):
                    miss.append((rn, en, want, got))
        checks.append(
            {
                "rule": "participation",
                "applied": part_ok,
                "recall": round(part_recall, 4),
                "detail": (
                    f"participation matched ({len(gold_parts)} roles)"
                    if not miss
                    else f"mismatched participation {miss[:4]}"
                ),
            }
        )
    else:
        checks.append(
            {
                "rule": "participation",
                "applied": True,
                "detail": "N/A — no participation annotations in gold",
                "skipped": True,
            }
        )

    gold_mv = _attrs_with_role(gold, "multivalued")
    if gold_mv:
        mv_recall, mv_ok = _multivalued_recall(predicted, gold)
        miss = [
            (e, a)
            for e, a in gold_mv
            if not _pred_has_multivalued(predicted, e, a, gold=gold)
        ]
        checks.append(
            {
                "rule": "multivalued_attr",
                "applied": mv_ok,
                "recall": round(mv_recall, 4),
                "detail": (
                    f"{len(gold_mv)} multivalued attrs preserved"
                    if not miss
                    else f"missing multivalued {miss[:4]}"
                ),
            }
        )
    else:
        checks.append(
            {
                "rule": "multivalued_attr",
                "applied": True,
                "detail": "N/A — no multivalued attrs in gold",
                "skipped": True,
            }
        )

    gold_comp = _attrs_with_role(gold, "composite")
    if gold_comp:
        miss = [
            (e, a)
            for e, a in gold_comp
            if not _pred_has_composite(predicted, e, a, gold)
        ]
        checks.append(
            {
                "rule": "composite_attr",
                "applied": len(miss) == 0,
                "detail": (
                    f"{len(gold_comp)} composite attrs preserved"
                    if not miss
                    else f"missing composite {miss[:4]}"
                ),
            }
        )
    else:
        checks.append(
            {
                "rule": "composite_attr",
                "applied": True,
                "detail": "N/A — no composite attrs in gold",
                "skipped": True,
            }
        )

    gold_nary = _gold_nary(gold)
    if gold_nary:
        ok = all(_pred_handles_nary(predicted, r) for r in gold_nary)
        checks.append(
            {
                "rule": "nary_rel",
                "applied": ok,
                "detail": (
                    f"{len(gold_nary)} n-ary relationships handled"
                    if ok
                    else f"missing n-ary encoding for {[r.name for r in gold_nary][:3]}"
                ),
            }
        )
    else:
        checks.append(
            {
                "rule": "nary_rel",
                "applied": True,
                "detail": "N/A — no n-ary relationships in gold",
                "skipped": True,
            }
        )

    active = [c for c in checks if not c.get("skipped")]
    procedural_accuracy = (
        round(sum(1 for c in active if c["applied"]) / len(active), 4) if active else 1.0
    )
    by_rule = {
        c["rule"]: {
            "applied": c["applied"],
            "skipped": bool(c.get("skipped")),
            "detail": c.get("detail"),
        }
        for c in checks
    }
    return {
        "procedural_accuracy": procedural_accuracy,
        "checks": checks,
        "by_rule": by_rule,
        "n_active": len(active),
        "n_passed": sum(1 for c in active if c["applied"]),
    }


def inventory_as_activation_graph(inventory: Dict[str, Any]) -> EERGraph:
    """
    Convert a Stage-1 fact inventory into an EER activation graph.

    Used only to decide which constraint families are in-scope at inference.
    Never reads gold. Extra inventory fields (multivalued lists, composite
    maps, ISA blocks) are folded into the IR so those families can activate.
    """
    if not isinstance(inventory, dict):
        return EERGraph()

    entities: Dict[str, Any] = {}
    raw_ents = inventory.get("entities") or {}
    if isinstance(raw_ents, list):
        tmp: Dict[str, Any] = {}
        for item in raw_ents:
            if isinstance(item, dict):
                name = item.get("name") or item.get("entity")
                if name:
                    tmp[str(name)] = item
            elif item:
                tmp[str(item)] = {}
        raw_ents = tmp
    if not isinstance(raw_ents, dict):
        raw_ents = {}

    for name, ed in raw_ents.items():
        if not isinstance(ed, dict):
            ed = {}
        attrs: List[Dict[str, Any]] = []
        seen_attr = set()
        for a in ed.get("attributes") or []:
            if isinstance(a, str):
                attrs.append({"name": a, "role": "simple"})
                seen_attr.add(a.lower())
            elif isinstance(a, dict) and a.get("name"):
                attrs.append(dict(a))
                seen_attr.add(str(a["name"]).lower())
        for mv in ed.get("multivalued") or []:
            nm = str(mv)
            if nm.lower() not in seen_attr:
                attrs.append({"name": nm, "role": "multivalued"})
                seen_attr.add(nm.lower())
            else:
                for a in attrs:
                    if str(a.get("name", "")).lower() == nm.lower():
                        a["role"] = "multivalued"
        for d in ed.get("derived") or []:
            nm = str(d)
            if nm.lower() not in seen_attr:
                attrs.append({"name": nm, "role": "derived"})
                seen_attr.add(nm.lower())
        comp = ed.get("composite") or {}
        if isinstance(comp, dict):
            for cname, parts in comp.items():
                nm = str(cname)
                payload = {
                    "name": nm,
                    "role": "composite",
                    "composite_of": list(parts or []) if not isinstance(parts, str) else [parts],
                }
                if nm.lower() not in seen_attr:
                    attrs.append(payload)
                    seen_attr.add(nm.lower())
                else:
                    for a in attrs:
                        if str(a.get("name", "")).lower() == nm.lower():
                            a["role"] = "composite"
                            a["composite_of"] = payload["composite_of"]
        entities[str(name)] = {
            "attributes": attrs,
            "primary_keys": list(ed.get("primary_keys") or []),
            "weak": bool(ed.get("weak", False)),
        }

    relationships: List[Dict[str, Any]] = []

    def _append_isa(rel: Dict[str, Any]) -> None:
        relationships.append(
            {
                "kind": "isa",
                "rel_name": rel.get("rel_name") or rel.get("name") or "IsA",
                "superclass": rel.get("superclass") or rel.get("super") or "",
                "subclasses": list(rel.get("subclasses") or rel.get("subs") or []),
                "disjoint": rel.get("disjoint"),
                "total": rel.get("total") or rel.get("complete"),
            }
        )

    raw_rels = inventory.get("relationships") or []
    if isinstance(raw_rels, dict):
        raw_rels = [
            {**(v if isinstance(v, dict) else {}), "name": k}
            for k, v in raw_rels.items()
        ]
    for rel in raw_rels:
        if not isinstance(rel, dict):
            continue
        if (
            rel.get("kind") == "isa"
            or ("superclass" in rel and "subclasses" in rel and "entities" not in rel)
        ):
            _append_isa(rel)
            continue
        relationships.append(
            {
                "name": rel.get("name") or rel.get("rel_name") or "",
                "entities": list(rel.get("entities") or rel.get("ends") or []),
                "cardinality": list(rel.get("cardinality") or []),
                "participation": list(rel.get("participation") or []),
                "attributes": list(rel.get("attributes") or []),
                "weak": bool(rel.get("weak", False)),
            }
        )
    for key in ("isa", "specializations", "generalizations"):
        block = inventory.get(key) or []
        if isinstance(block, dict):
            block = [block]
        for item in block:
            if isinstance(item, dict):
                _append_isa(item)

    try:
        return from_dict({"entities": entities, "relationships": relationships})
    except Exception:
        return EERGraph()


def apply_inventory_attr_roles(predicted: EERGraph, inventory: Dict[str, Any]) -> None:
    """
    Copy multivalued/composite/derived roles from a Stage-1 inventory onto ``predicted``.

    Deployable post-step: refine LLM output often drops specialized attribute roles
    even when the inventory captured them; re-bind before scoring FEV.
    """
    activation = inventory_as_activation_graph(inventory if isinstance(inventory, dict) else {})
    for ename, act_ent in activation.entities.items():
        pred_ent = _find_entity(predicted, ename)
        if pred_ent is None:
            continue
        for act_attr in act_ent.attributes:
            role = (act_attr.role or "simple").lower()
            if role == "simple":
                continue
            matched = False
            for pred_attr in pred_ent.attributes:
                if _attr_names_equivalent(_attr_field_name(pred_attr.name), act_attr.name):
                    pred_attr.role = role
                    if role == "composite":
                        pred_attr.composite_of = list(act_attr.composite_of or [])
                    matched = True
                    break
            if not matched:
                from ..ir import Attribute

                pred_ent.attributes.append(
                    Attribute(
                        name=act_attr.name,
                        role=role,
                        composite_of=list(act_attr.composite_of or [])
                        if role == "composite"
                        else None,
                    )
                )


def merge_specialized_roles_from_donor(donor: EERGraph, target: EERGraph) -> None:
    """Copy composite/multivalued/derived roles from donor onto target (same stack)."""
    for ename, ent in donor.entities.items():
        te = _find_entity(target, ename)
        if te is None:
            for pn, cand in target.entities.items():
                if _norm_name(pn) == _norm_name(ename):
                    te = cand
                    break
        if te is None:
            continue
        for attr in ent.attributes:
            role = (attr.role or "simple").lower()
            if role not in ("multivalued", "composite", "derived"):
                continue
            matched = False
            for ta in te.attributes:
                if _attr_names_equivalent(_attr_field_name(ta.name), _attr_field_name(attr.name)):
                    if role in ("multivalued", "derived") or (
                        role == "composite"
                        and (ta.role or "simple").lower() != "composite"
                    ):
                        ta.role = role
                        if role == "composite":
                            ta.composite_of = list(attr.composite_of or [])
                    matched = True
                    break
            if not matched:
                from ..ir import Attribute

                te.attributes.append(
                    Attribute(
                        name=attr.name,
                        role=role,
                        composite_of=list(attr.composite_of or []) if role == "composite" else None,
                    )
                )


def merge_isa_from_donor(donor: EERGraph, target: EERGraph) -> None:
    """Union-merge ISA hierarchies from donor onto target (deployable stack finalize)."""
    from ..ir import ISARelationship as ISA

    existing: set = set()
    for rel in _pred_isa_rels(target):
        for sub in rel.subclasses:
            existing.add((_norm_name(rel.superclass), _norm_name(sub)))

    for rel in _pred_isa_rels(donor):
        for sub in rel.subclasses:
            key = (_norm_name(rel.superclass), _norm_name(sub))
            if key in existing:
                continue
            target.relationships.append(
                ISA(
                    rel_name=getattr(rel, "rel_name", None) or "IsA",
                    superclass=rel.superclass,
                    subclasses=[sub],
                    disjoint=rel.disjoint,
                    total=rel.total,
                )
            )
            existing.add(key)


def merge_isa_from_inventory(predicted: EERGraph, inventory: Dict[str, Any]) -> None:
    """Materialize inventory ISA links onto the predicted graph if missing."""
    if not isinstance(inventory, dict):
        return
    activation = inventory_as_activation_graph(inventory)
    merge_isa_from_donor(activation, predicted)


def sanitize_mv_roles_from_inventory(predicted: EERGraph, inventory: Dict[str, Any]) -> None:
    """
    Keep multivalued roles only on inventory-listed attrs; demote spurious MV tags
    (e.g., person_id/name) that hurt gold-free scoring.
    """
    if not isinstance(inventory, dict):
        return
    ents = inventory.get("entities") or {}
    if not isinstance(ents, dict):
        return
    for ename, ed in ents.items():
        if not isinstance(ed, dict):
            continue
        allowed = {
            _norm_name(str(a))
            for a in (ed.get("multivalued") or [])
            if a
        }
        if not allowed:
            continue
        pe = _find_entity(predicted, ename)
        if pe is None:
            continue
        for attr in pe.attributes:
            if (attr.role or "simple").lower() != "multivalued":
                continue
            if not any(_attr_names_equivalent(attr.name, a) for a in (ed.get("multivalued") or [])):
                attr.role = "simple"


def merge_participation_from_donor(donor: EERGraph, target: EERGraph) -> None:
    """Copy relationship participation vectors from donor onto target (endpoint-aligned)."""
    for drel in donor.relationships:
        if not isinstance(drel, BinaryRelationship) or not drel.participation:
            continue
        d_eps = _rel_endpoint_set(drel)
        for trel in target.relationships:
            if not isinstance(trel, BinaryRelationship):
                continue
            if not _endpoints_equivalent(_rel_endpoint_set(trel), d_eps):
                continue
            if not trel.participation:
                trel.participation = list(drel.participation)
            else:
                merged = list(trel.participation)
                for i, part in enumerate(drel.participation):
                    if i >= len(merged) or not str(merged[i]).strip():
                        if i < len(merged):
                            merged[i] = part
                        else:
                            merged.append(part)
                trel.participation = merged
            break


def inventory_attr_gap_failures(
    predicted: EERGraph,
    inventory: Dict[str, Any],
) -> List[str]:
    """
    Gold-free failures for composite/multivalued present in inventory but missing
    on the draft graph (forces Stage-2 refine even when other checks pass).
    """
    if not isinstance(inventory, dict):
        return []
    activation = inventory_as_activation_graph(inventory)
    failures: List[str] = []
    for ename, act_ent in activation.entities.items():
        pe = _find_entity(predicted, ename)
        if pe is None:
            for pn, cand in predicted.entities.items():
                if _norm_name(pn) == _norm_name(ename):
                    pe = cand
                    break
        for act_attr in act_ent.attributes:
            role = (act_attr.role or "simple").lower()
            if role not in ("multivalued", "composite"):
                continue
            aname = act_attr.name
            if not _pred_has_attr_role(predicted, ename, aname, role):
                rule = "multivalued_attr" if role == "multivalued" else "composite_attr"
                parts = f" ({list(act_attr.composite_of or [])})" if role == "composite" else ""
                failures.append(
                    f"- FAIL [{rule}]: inventory requires {ename}.{aname}{parts} on draft"
                )
    return failures


def score_procedural_from_inventory(
    predicted: EERGraph,
    inventory: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Gold-free inference checker: activate rule families from the Stage-1
    inventory, then pass/fail on the predicted graph. Never reads gold.
    """
    activation = inventory_as_activation_graph(
        inventory if isinstance(inventory, dict) else {}
    )
    out = score_procedural_application(predicted, activation)
    out["activation"] = "inventory"
    return out


def score_declarative_procedural(
    predicted: EERGraph,
    gold: EERGraph,
    use_llm: bool = False,
    model: Optional[str] = None,
    declarative_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Combined probe: declarative knowledge vs procedural application.

    Hallucination/error taxonomy:
      - knowledge gap: declarative fail
      - application failure: declarative pass, procedural fail
    """
    decl = declarative_cache or run_declarative_probes(use_llm=use_llm, model=model)
    proc = score_procedural_application(predicted, gold)

    decl_acc = decl.get("declarative_accuracy")
    proc_acc = proc["procedural_accuracy"]

    if decl_acc is None:
        gap_type = "unknown"
    elif decl_acc < 0.5 and proc_acc < 0.5:
        gap_type = "knowledge_gap"
    elif decl_acc >= 0.5 and proc_acc < 0.5:
        gap_type = "application_failure"
    elif decl_acc >= 0.5 and proc_acc >= 0.5:
        gap_type = "aligned"
    else:
        gap_type = "procedural_better_than_declarative"

    return {
        "method": "declarative_procedural",
        "declarative": decl,
        "procedural": proc,
        "gap_type": gap_type,
        "diagramnesia_gap": gap_type == "application_failure",
    }
