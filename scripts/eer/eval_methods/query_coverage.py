"""
Requirements-to-query preservation after EER→relational mapping.

Gold graph G* induces a set of canonical information needs Q(G*):
entity tables, attributes, keys, relationship paths, cardinalities, and
weak identification. A predicted graph G is scored for:

  answerability A(q,G): required entities / attributes / paths exist
  semantic support C(q,G): A holds and gold constraints are not violated

Omission (requirements channel) removes answerability.
Procedural (modeling) errors keep a path but corrupt constraint semantics.
Neither score uses an LLM. Mapping uses the same deterministic DDL helper
as execution-match.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .execution_match import graph_to_executable_ddl
from ..ir import BinaryRelationship, EERGraph, ISARelationship
from ..semantic_match import label_similarity


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


def match_entity(graph: EERGraph, name: str, thresh: float = 0.55) -> Optional[str]:
    """Return a predicted entity label aligned to ``name``, or None."""
    target = _norm(name)
    for n in graph.entities:
        if _norm(n) == target:
            return n
    best_n, best_sc = None, -1.0
    for n in graph.entities:
        sc = label_similarity(name, n)
        if sc > best_sc:
            best_n, best_sc = n, sc
    return best_n if best_n is not None and best_sc >= thresh else None


def _attr_names(ent) -> List[str]:
    out: List[str] = []
    for a in ent.attributes or []:
        if isinstance(a, str):
            out.append(a)
        elif isinstance(a, dict):
            out.append(str(a.get("name") or ""))
        else:
            out.append(str(getattr(a, "name", a) or ""))
    return [x for x in out if x]


def _has_attr(ent, attr: str, thresh: float = 0.50) -> bool:
    t = _norm(attr)
    names = [str(n) for n in _attr_names(ent)] + [str(p) for p in (ent.primary_keys or [])]
    if any(_norm(n) == t for n in names):
        return True
    return any(label_similarity(attr, n) >= thresh for n in names)


def _is_mn(rel: BinaryRelationship) -> bool:
    cards = [c.upper() for c in (rel.cardinality or [])]
    return cards.count("N") + cards.count("M") >= 2


def _card_tuple(rel: BinaryRelationship) -> Tuple[str, ...]:
    return tuple(c.upper() for c in (rel.cardinality or []) if str(c).strip())


def _rel_connects(graph: EERGraph, a: str, b: str) -> bool:
    """True if some binary relationship links matched endpoints a,b."""
    na, nb = _norm(a), _norm(b)
    for rel in graph.relationships:
        if not isinstance(rel, BinaryRelationship) or len(rel.entities) < 2:
            continue
        ends = {_norm(e) for e in rel.entities}
        if na in ends and nb in ends:
            return True
    return False


def _matched_rel(graph: EERGraph, gold_rel: BinaryRelationship) -> Optional[BinaryRelationship]:
    """Find a predicted binary rel with aligned endpoints (name is secondary)."""
    if len(gold_rel.entities) < 2:
        return None
    g0 = match_entity(graph, gold_rel.entities[0])
    g1 = match_entity(graph, gold_rel.entities[1])
    if not g0 or not g1:
        return None
    n0, n1 = _norm(g0), _norm(g1)
    named = []
    for rel in graph.relationships:
        if not isinstance(rel, BinaryRelationship) or len(rel.entities) < 2:
            continue
        ends = {_norm(e) for e in rel.entities}
        if n0 in ends and n1 in ends:
            named.append(rel)
    if not named:
        return None
    want = _norm(gold_rel.name)
    for rel in named:
        if _norm(rel.name) == want or label_similarity(gold_rel.name, rel.name) >= 0.50:
            return rel
    return named[0]


def gold_information_needs(gold: EERGraph) -> List[Dict[str, Any]]:
    """Canonical queries Q(G*) induced by the gold conceptual schema."""
    qs: List[Dict[str, Any]] = []
    for name, ent in gold.entities.items():
        qs.append({"id": f"ent:{name}", "kind": "entity", "entity": name})
        if ent.primary_keys:
            qs.append(
                {
                    "id": f"pk:{name}",
                    "kind": "key",
                    "entity": name,
                    "channel": "procedural",
                }
            )
        for aname in _attr_names(ent):
            qs.append(
                {
                    "id": f"attr:{name}.{aname}",
                    "kind": "attribute",
                    "entity": name,
                    "attr": aname,
                }
            )
        if ent.weak:
            qs.append(
                {
                    "id": f"weak:{name}",
                    "kind": "weak",
                    "entity": name,
                    "channel": "procedural",
                }
            )
    for rel in gold.relationships:
        if isinstance(rel, ISARelationship):
            for sub in rel.subclasses:
                qs.append(
                    {
                        "id": f"isa:{rel.superclass}->{sub}",
                        "kind": "isa",
                        "super": rel.superclass,
                        "sub": sub,
                    }
                )
            continue
        if not isinstance(rel, BinaryRelationship) or len(rel.entities) < 2:
            continue
        e0, e1 = rel.entities[0], rel.entities[1]
        qs.append(
            {
                "id": f"path:{rel.name}:{e0}-{e1}",
                "kind": "path",
                "rel": rel.name,
                "e0": e0,
                "e1": e1,
            }
        )
        cards = _card_tuple(rel)
        if cards:
            qs.append(
                {
                    "id": f"card:{rel.name}",
                    "kind": "cardinality",
                    "rel": rel.name,
                    "e0": e0,
                    "e1": e1,
                    "gold_card": list(cards),
                    "channel": "procedural",
                }
            )
        if _is_mn(rel):
            qs.append(
                {
                    "id": f"mn:{rel.name}",
                    "kind": "mn",
                    "rel": rel.name,
                    "e0": e0,
                    "e1": e1,
                    "channel": "procedural",
                }
            )
    return qs


def score_need(q: Dict[str, Any], pred: EERGraph, gold: EERGraph) -> Dict[str, Any]:
    """Return answerability A and semantic support C for one information need."""
    kind = q["kind"]
    a = False
    c = False
    note = ""
    if kind == "entity":
        hit = match_entity(pred, q["entity"])
        a = hit is not None
        c = a
        note = hit or "missing entity"
    elif kind == "attribute":
        hit = match_entity(pred, q["entity"])
        a = bool(hit and _has_attr(pred.entities[hit], q["attr"]))
        c = a
        note = "attr ok" if a else "missing attribute"
    elif kind == "key":
        hit = match_entity(pred, q["entity"])
        a = hit is not None
        c = bool(hit and pred.entities[hit].primary_keys)
        note = "pk present" if c else ("entity without pk" if a else "missing entity")
    elif kind == "weak":
        hit = match_entity(pred, q["entity"])
        a = hit is not None
        c = bool(hit and pred.entities[hit].weak)
        note = "weak marked" if c else ("entity not weak" if a else "missing entity")
    elif kind == "path":
        e0 = match_entity(pred, q["e0"])
        e1 = match_entity(pred, q["e1"])
        a = bool(e0 and e1 and _rel_connects(pred, e0, e1))
        c = a
        note = "path present" if a else "missing relationship path"
    elif kind == "cardinality":
        rel = _matched_rel(pred, BinaryRelationship(q["rel"], [q["e0"], q["e1"]]))
        e0 = match_entity(pred, q["e0"])
        e1 = match_entity(pred, q["e1"])
        a = bool(e0 and e1 and _rel_connects(pred, e0, e1))
        gold_c = tuple(x.upper() for x in q.get("gold_card") or [])
        pred_c = _card_tuple(rel) if rel else ()
        c = bool(a and pred_c and set(pred_c) == set(gold_c))
        note = f"pred {list(pred_c) or '[]'} vs gold {list(gold_c)}"
    elif kind == "mn":
        rel = _matched_rel(pred, BinaryRelationship(q["rel"], [q["e0"], q["e1"]]))
        e0 = match_entity(pred, q["e0"])
        e1 = match_entity(pred, q["e1"])
        a = bool(e0 and e1 and _rel_connects(pred, e0, e1))
        c = bool(a and rel is not None and _is_mn(rel))
        note = "M:N encoded" if c else ("path not M:N" if a else "missing path")
    elif kind == "isa":
        a = bool(match_entity(pred, q["super"]) and match_entity(pred, q["sub"]))
        c = False
        if a:
            for rel in pred.relationships:
                if isinstance(rel, ISARelationship):
                    if match_entity(pred, q["super"]) and any(
                        _norm(s) == _norm(q["sub"]) for s in rel.subclasses
                    ):
                        c = True
                        break
        note = "ISA present" if c else ("entities without ISA" if a else "missing ends")
    else:
        note = f"unknown kind {kind}"
    return {
        "id": q["id"],
        "kind": kind,
        "channel": q.get("channel", "omission"),
        "answerable": a,
        "supported": c,
        "note": note,
    }


def ddl_fk_coverage(gold: EERGraph, pred: EERGraph) -> Dict[str, float]:
    """
    After deterministic mapping, fraction of gold binary relationships whose
    mapped tables exist and are connected by some FK-ish ALTER in predicted DDL.
    """
    gold_rels = [
        r
        for r in gold.relationships
        if isinstance(r, BinaryRelationship) and len(r.entities) == 2
    ]
    if not gold_rels:
        return {"n": 0.0, "fk_path": 1.0, "tables": 1.0}
    try:
        pred_ddl, _ = graph_to_executable_ddl(pred)
    except Exception:
        return {"n": float(len(gold_rels)), "tables": 0.0, "fk_path": 0.0}
    ddl_l = pred_ddl.lower()
    n_tab = n_fk = 0
    for rel in gold_rels:
        t0 = match_entity(pred, rel.entities[0])
        t1 = match_entity(pred, rel.entities[1])
        if not t0 or not t1:
            continue
        n_tab += 1
        a, b = _norm(t0), _norm(t1)
        # Heuristic: both table names appear and REFERENCES is present nearby.
        if a in _norm(ddl_l) and b in _norm(ddl_l) and "references" in ddl_l:
            n_fk += 1
    return {
        "n": float(len(gold_rels)),
        "tables": round(n_tab / len(gold_rels), 4),
        "fk_path": round(n_fk / len(gold_rels), 4),
    }


def score_query_coverage(gold: EERGraph, pred: EERGraph) -> Dict[str, Any]:
    """Aggregate A and C over Q(G*), plus omission vs procedural split."""
    needs = gold_information_needs(gold)
    rows = [score_need(q, pred, gold) for q in needs]
    n = len(rows) or 1
    n_a = sum(1 for r in rows if r["answerable"])
    n_c = sum(1 for r in rows if r["supported"])
    omit = [r for r in rows if not r["answerable"]]
    proc = [r for r in rows if r["answerable"] and not r["supported"]]
    by_kind: Dict[str, Dict[str, float]] = {}
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {
            "n": float(len(sub)),
            "answerable": round(sum(1 for r in sub if r["answerable"]) / len(sub), 4),
            "supported": round(sum(1 for r in sub if r["supported"]) / len(sub), 4),
        }
    ddl = ddl_fk_coverage(gold, pred)
    return {
        "n_queries": len(rows),
        "answerability": round(n_a / n, 4),
        "semantic_support": round(n_c / n, 4),
        "n_omission": len(omit),
        "n_procedural": len(proc),
        "omission_rate": round(len(omit) / n, 4),
        "procedural_corrupt_rate": round(len(proc) / n, 4),
        "by_kind": by_kind,
        "ddl": ddl,
    }
