"""
Convert heterogeneous raw JSON schemas into the canonical EER IR.

Supported input families:
  - conceptual: dict entities + list relationships (Real-world / GUI format)
  - relational:  list entities + FK edges (Spider / SQL benchmark format)
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

from .ir import Attribute, BinaryRelationship, EERGraph, Entity, ISARelationship


def detect_format(data: Dict[str, Any]) -> str:
    """Return ``conceptual``, ``relational``, or ``unknown`` for raw JSON."""
    entities = data.get("entities")
    if isinstance(entities, dict):
        return "conceptual"
    if isinstance(entities, list) and entities:
        first = entities[0]
        if isinstance(first, dict) and "name" in first:
            return "relational"
    return "unknown"


def _normalize_composite(raw: Any) -> Dict[str, List[str]]:
    """Normalize composite attribute dict/list variants."""
    result: Dict[str, List[str]] = {}
    if isinstance(raw, dict):
        for name, subs in raw.items():
            result[name] = list(subs) if isinstance(subs, (list, tuple)) else [subs]
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                for name, subs in item.items():
                    result[name] = list(subs) if isinstance(subs, (list, tuple)) else [subs]
    return result


def _parse_attr_entry(a: Any) -> Optional[Tuple[str, str, Optional[List[str]]]]:
    """
    Normalize attribute entries that may be plain strings, dicts, or stringified dicts
    (a common LLM serialization bug: \"{'name': 'phone_number', ...}\").
    """
    if isinstance(a, dict) and a.get("name"):
        role = str(a.get("role") or "simple")
        comp = (
            list(a["composite_of"])
            if isinstance(a.get("composite_of"), (list, tuple))
            else None
        )
        return str(a["name"]), role, comp
    if isinstance(a, str):
        s = a.strip()
        if s.startswith("{") and "name" in s:
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, dict) and parsed.get("name"):
                    role = str(parsed.get("role") or "simple")
                    comp = (
                        list(parsed["composite_of"])
                        if isinstance(parsed.get("composite_of"), (list, tuple))
                        else None
                    )
                    return str(parsed["name"]), role, comp
            except (SyntaxError, ValueError):
                pass
        return s, "simple", None
    return None


def _conceptual_to_ir(data: Dict[str, Any], source: str = "", source_id: str = "") -> EERGraph:
    """Map Family-1 conceptual JSON into canonical IR."""
    graph = EERGraph(source=source, source_id=source_id)

    def _attr_key(name: str) -> str:
        return re.sub(r"[_\- .]", "", (name or "").lower())

    def _upsert_attr(
        attrs: List[Attribute],
        idx: Dict[str, int],
        name: str,
        role: str = "simple",
        composite_of: Optional[List[str]] = None,
    ) -> None:
        """Merge attrs by normalized name; specialized roles beat simple."""
        key = _attr_key(name)
        role_l = (role or "simple").lower()
        if key in idx:
            i = idx[key]
            cur = attrs[i]
            cur_role = (cur.role or "simple").lower()
            rank = {"simple": 0, "derived": 1, "multivalued": 2, "composite": 3}
            if rank.get(role_l, 0) >= rank.get(cur_role, 0):
                attrs[i] = Attribute(
                    name=name,
                    role=role_l,
                    composite_of=composite_of if role_l == "composite" else cur.composite_of,
                )
        else:
            idx[key] = len(attrs)
            attrs.append(
                Attribute(
                    name=name,
                    role=role_l,
                    composite_of=composite_of if role_l == "composite" else None,
                )
            )

    for ent_name, ent_val in (data.get("entities") or {}).items():
        attrs: List[Attribute] = []
        idx: Dict[str, int] = {}
        for a in ent_val.get("attributes", []) or []:
            parsed = _parse_attr_entry(a)
            if parsed is None:
                continue
            aname, role, composite_of = parsed
            _upsert_attr(
                attrs,
                idx,
                aname,
                role=role,
                composite_of=composite_of,
            )

        composite = _normalize_composite(ent_val.get("composite"))
        for comp_name, parts in composite.items():
            _upsert_attr(
                attrs,
                idx,
                comp_name,
                role="composite",
                composite_of=list(parts or []),
            )

        for mv in ent_val.get("multivalued", []) or []:
            _upsert_attr(attrs, idx, str(mv), role="multivalued")

        for dv in ent_val.get("derived", []) or []:
            _upsert_attr(attrs, idx, str(dv), role="derived")

        graph.entities[ent_name] = Entity(
            name=ent_name,
            attributes=attrs,
            primary_keys=list(ent_val.get("primary_keys", []) or []),
            weak=bool(ent_val.get("weak", False)),
        )

    for rel in data.get("relationships", []) or []:
        if "superclass" in rel:
            graph.relationships.append(
                ISARelationship(
                    rel_name=rel.get("rel_name", "IsA"),
                    superclass=rel["superclass"],
                    subclasses=list(rel.get("subclasses") or []),
                    disjoint=rel.get("disjoint"),
                    total=rel.get("total"),
                )
            )
        elif "entities" in rel:
            graph.relationships.append(
                BinaryRelationship(
                    name=rel.get("name", ""),
                    entities=list(rel.get("entities", [])),
                    cardinality=list(rel.get("cardinality", []) or []),
                    participation=list(rel.get("participation", []) or []),
                    attributes=list(rel.get("attributes", []) or []),
                    weak=bool(rel.get("weak", False)),
                )
            )

    return graph


def _infer_cardinality_from_fk(
    source_entity: str,
    source_key: str,
    target_entity: str,
    target_key: str,
    entities: Dict[str, Entity],
) -> Tuple[List[str], List[str]]:
    """
    Infer 1:N cardinality for a FK edge.

    The FK-holding (source) side is ``N``; the referenced (target) side is ``1``.
    """
    return ["N", "1"], ["partial", "partial"]


def _is_junction_table(ent_name: str, entity: Entity, all_fks: List[Dict[str, str]]) -> bool:
    """Heuristic: table whose PK columns are all FKs → association entity."""
    if len(entity.primary_keys) < 2:
        return False
    pk_set = set(entity.primary_keys)
    fk_cols = {fk["source_key"] for fk in all_fks if fk["source_entity"] == ent_name}
    return pk_set.issubset(fk_cols) and len(pk_set) >= 2


def _relational_to_ir(data: Dict[str, Any], source: str = "", source_id: str = "") -> EERGraph:
    """Map Family-2 relational / Spider JSON into conceptual-style IR."""
    graph = EERGraph(source=source, source_id=source_id)
    raw_entities = data.get("entities", [])
    raw_rels = data.get("relationships", [])

    # Build entities from table definitions
    for table in raw_entities:
        name = table["name"]
        attrs: List[Attribute] = []
        pks: List[str] = []
        for col in table.get("attributes", []):
            col_name = col["name"]
            attrs.append(
                Attribute(
                    name=col_name,
                    role="simple",
                    data_type=col.get("type"),
                )
            )
            if col.get("primary_key"):
                pks.append(col_name)
        graph.entities[name] = Entity(name=name, attributes=attrs, primary_keys=pks)

    # Infer PKs from naming convention when parser missed them
    for name, ent in graph.entities.items():
        if not ent.primary_keys:
            for a in ent.attributes:
                lower = a.name.lower()
                if lower in ("id", f"{name.lower()}_id") or lower.endswith("_id") and lower == f"{name.lower()}_id":
                    ent.primary_keys = [a.name]
                    break
            if not ent.primary_keys and ent.attributes:
                # Single-column tables: first column is often PK
                if len(ent.attributes) == 1:
                    ent.primary_keys = [ent.attributes[0].name]

    fk_edges = [r for r in raw_rels if r.get("type") in ("foreign_key", None, "FK")]

    # Detect junction tables → convert to M:N relationships instead of entities
    junction_names: set = set()
    for name, ent in graph.entities.items():
        if _is_junction_table(name, ent, fk_edges):
            junction_names.add(name)

    for jname in junction_names:
        j_fks = [fk for fk in fk_edges if fk["source_entity"] == jname]
        if len(j_fks) >= 2:
            ent_a = j_fks[0]["target_entity"]
            ent_b = j_fks[1]["target_entity"]
            rel_name = f"Associates_{ent_a}_{ent_b}"
            graph.relationships.append(
                BinaryRelationship(
                    name=rel_name,
                    entities=[ent_a, ent_b],
                    cardinality=["M", "N"],
                    participation=["partial", "partial"],
                )
            )
        del graph.entities[jname]

    # Remaining FK edges → 1:N binary relationships
    seen_pairs: set = set()
    for fk in fk_edges:
        src = fk["source_entity"]
        tgt = fk["target_entity"]
        if src in junction_names:
            continue
        pair = tuple(sorted([src, tgt]))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        card, part = _infer_cardinality_from_fk(
            src, fk.get("source_key", ""), tgt, fk.get("target_key", ""), graph.entities
        )
        rel_name = f"References_{src}_to_{tgt}"
        graph.relationships.append(
            BinaryRelationship(
                name=rel_name,
                entities=[src, tgt],
                cardinality=card,
                participation=part,
            )
        )

    return graph


def to_canonical(
    data: Dict[str, Any],
    source: str = "",
    source_id: str = "",
) -> EERGraph:
    """Auto-detect format and convert raw JSON to canonical EERGraph."""
    fmt = detect_format(data)
    if fmt == "conceptual":
        return _conceptual_to_ir(data, source=source, source_id=source_id)
    if fmt == "relational":
        return _relational_to_ir(data, source=source, source_id=source_id)
    raise ValueError(f"Unrecognized schema format (entities type={type(data.get('entities')).__name__})")
