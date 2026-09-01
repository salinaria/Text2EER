"""
Project external Text2Schema / NL-to-schema gold into TTD EER IR.

This is a *logical table-as-entity* projection, not native 3NF / ERDot /
physical-catalog scoring:

- tables become entities (attributes + primary keys);
- foreign keys become binary relationships (child N, parent 1 when filled);
- junction tables are kept as entities (closer to logical gold than collapsing
  them to M:N);
- ISA / weak / participation / n-ary families stay idle.

Use node/edge F1 on the projection. Do not treat procedure as comparable to
TTD's published 54-case pin, and do not merge these packs into that pin.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..ir import from_dict, to_dict

RESEARCH = Path(__file__).resolve().parents[3]
EXTERNAL = RESEARCH / "Dataset" / "external"

_REL_RE = re.compile(
    r"^\s*(?P<left>[^:]+):(?P<lcol>\S+)\s+"
    r"(?P<lcard>[*1NMnm])--(?P<rcard>[*1NMnm])\s+"
    r"(?P<right>[^:]+):(?P<rcol>\S+)\s*$"
)


def _card_token(raw: str) -> str:
    """Map ERDot / FK cardinality glyphs onto TTD's 1/N vocabulary."""
    t = raw.strip()
    if t in {"*", "N", "n", "M", "m"}:
        return "N"
    return "1"


def _empty_ir(source: str, source_id: str) -> Dict[str, Any]:
    return to_dict(
        from_dict(
            {
                "entities": {},
                "relationships": [],
                "source": source,
                "source_id": source_id,
            }
        )
    )


def tables_and_fks_to_ir(
    tables: Dict[str, Dict[str, List[str]]],
    fks: Iterable[Tuple[str, str, str, str]],
    *,
    source: str,
    source_id: str,
    fill_cardinality: bool = True,
    named_edges: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build canonical IR from table specs and FK (or ER) edges.

    ``tables`` maps name → ``{"attributes": [...], "primary_keys": [...]}``.
    Each FK tuple is ``(child_table, child_col, parent_table, parent_col)``.
    ``named_edges``, when set, replace FK-inferred edges (Menezes relations).
    """
    entities: Dict[str, Any] = {}
    for name, spec in tables.items():
        if not name:
            continue
        attrs = [a for a in (spec.get("attributes") or []) if a]
        pks = [k for k in (spec.get("primary_keys") or []) if k]
        entities[name] = {
            "attributes": [{"name": a} for a in attrs],
            "primary_keys": pks,
            "weak": False,
            "unresolved": [],
        }

    if named_edges is not None:
        edge_iter = list(named_edges)
    else:
        edge_iter = []
        for child, _ccol, parent, _pcol in fks:
            if child not in entities or parent not in entities or child == parent:
                continue
            card = ["N", "1"] if fill_cardinality else []
            edge_iter.append(
                {
                    "name": f"{child}_to_{parent}",
                    "entities": [child, parent],
                    "cardinality": card,
                }
            )

    relationships: List[Dict[str, Any]] = []
    seen_pairs = set()
    for edge in edge_iter:
        ents = [e for e in edge.get("entities") or [] if e in entities]
        if len(ents) < 2:
            continue
        pair = tuple(sorted(ents[:2]))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        card = list(edge.get("cardinality") or [])
        if not fill_cardinality:
            card = []
        relationships.append(
            {
                "kind": "binary",
                "name": edge.get("name") or f"{ents[0]}_to_{ents[1]}",
                "entities": ents,
                "cardinality": card,
                "participation": [],
                "attributes": [],
                "weak": False,
                "unresolved": [],
            }
        )

    return to_dict(
        from_dict(
            {
                "entities": entities,
                "relationships": relationships,
                "source": source,
                "source_id": source_id,
            }
        )
    )


def _fk_pairs_from_rschema(table: str, spec: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
    """Parse RSchema ``Foreign key`` maps; skip composite / nested leftovers."""
    out: List[Tuple[str, str, str, str]] = []
    raw = spec.get("Foreign key") or {}
    if not isinstance(raw, dict):
        return out
    for col, ref in raw.items():
        if not isinstance(ref, dict):
            continue
        for parent, parent_col in ref.items():
            if isinstance(parent_col, str) and parent_col and isinstance(parent, str):
                out.append((table, str(col), parent, parent_col))
    return out


def rschema_record_to_pack(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one RSchema ``{id, question, answer}`` row to a TTD pack record."""
    rid = str(row.get("id") or "")
    notes: List[str] = []
    answer = row.get("answer") or {}
    tables: Dict[str, Dict[str, List[str]]] = {}
    fks: List[Tuple[str, str, str, str]] = []
    if not isinstance(answer, dict):
        notes.append("answer_not_dict")
        answer = {}
    for tname, spec in answer.items():
        if not isinstance(spec, dict):
            notes.append(f"skip_table:{tname}")
            continue
        tables[tname] = {
            "attributes": list(spec.get("Attributes") or []),
            "primary_keys": list(spec.get("Primary key") or []),
        }
        fks.extend(_fk_pairs_from_rschema(tname, spec))
        nested = spec.get("Foreign key") or {}
        if isinstance(nested, dict):
            for col, ref in nested.items():
                if isinstance(ref, dict) and any(
                    not isinstance(v, str) for v in ref.values()
                ):
                    notes.append(f"skipped_composite_fk:{tname}.{col}")
    gold = tables_and_fks_to_ir(
        tables, fks, source="rschema", source_id=rid, fill_cardinality=True
    )
    return {
        "id": f"rschema:{rid}",
        "source": "rschema",
        "text": str(row.get("question") or ""),
        "gold": gold,
        "n_tables": len(tables),
        "n_fks": len(fks),
        "conversion_notes": notes,
    }


def _parse_menezes_col(raw: str) -> Tuple[str, bool, bool]:
    """Strip ERDot ``*pk`` / ``+fk`` prefixes from a column name."""
    name = raw.strip()
    is_pk = name.startswith("*")
    is_fk = name.startswith("+")
    if is_pk or is_fk:
        name = name[1:]
    return name, is_pk, is_fk


def menezes_json_to_pack(
    raw: Dict[str, Any], *, text: str, case_id: str, split: str
) -> Dict[str, Any]:
    """Convert one Menezes ERDot JSON object plus requirement text."""
    notes: List[str] = []
    tables: Dict[str, Dict[str, List[str]]] = {}
    fk_edges: List[Tuple[str, str, str, str]] = []
    for tname, cols in (raw.get("tables") or {}).items():
        attrs: List[str] = []
        pks: List[str] = []
        if isinstance(cols, dict):
            for col, _typ in cols.items():
                cname, is_pk, is_fk = _parse_menezes_col(str(col))
                if not cname:
                    continue
                attrs.append(cname)
                if is_pk:
                    pks.append(cname)
                if is_fk:
                    fk_edges.append((tname, cname, "", cname))
        tables[tname] = {"attributes": attrs, "primary_keys": pks}

    named_edges: List[Dict[str, Any]] = []
    for rel in raw.get("relations") or []:
        m = _REL_RE.match(str(rel))
        if not m:
            notes.append(f"unparsed_relation:{rel}")
            continue
        left, right = m.group("left").strip(), m.group("right").strip()
        named_edges.append(
            {
                "name": f"{left}_to_{right}",
                "entities": [left, right],
                "cardinality": [
                    _card_token(m.group("lcard")),
                    _card_token(m.group("rcard")),
                ],
            }
        )

    # Fallback: unmatched +fk columns, if the relations list was empty.
    if not named_edges:
        resolved: List[Tuple[str, str, str, str]] = []
        for child, ccol, _parent, _pcol in fk_edges:
            parent = None
            for tname, spec in tables.items():
                if tname != child and ccol in (spec.get("primary_keys") or []):
                    parent = tname
                    break
            if parent:
                resolved.append((child, ccol, parent, ccol))
            else:
                notes.append(f"unresolved_fk:{child}.{ccol}")
        gold = tables_and_fks_to_ir(
            tables,
            resolved,
            source="menezes",
            source_id=case_id,
            fill_cardinality=True,
        )
    else:
        gold = tables_and_fks_to_ir(
            tables,
            [],
            source="menezes",
            source_id=case_id,
            fill_cardinality=True,
            named_edges=named_edges,
        )

    return {
        "id": f"menezes:{split}:{case_id}",
        "source": "menezes",
        "split": split,
        "text": text,
        "gold": gold,
        "n_tables": len(tables),
        "n_relations": len(named_edges),
        "conversion_notes": notes,
    }


def scribbledb_record_to_pack(
    row: Dict[str, Any], *, corpus: str
) -> Dict[str, Any]:
    """Convert one ScribbleDB ``nl_description`` + ``ground_truth_schema`` row."""
    rid = str(row.get("id") or "")
    notes: List[str] = []
    schema = row.get("ground_truth_schema") or {}
    tables: Dict[str, Dict[str, List[str]]] = {}
    for table in schema.get("tables") or []:
        if not isinstance(table, dict):
            continue
        name = str(table.get("name") or "")
        cols = []
        for col in table.get("columns") or []:
            if isinstance(col, dict) and col.get("name"):
                cols.append(str(col["name"]))
            elif isinstance(col, str):
                cols.append(col)
        pk = table.get("pk")
        if isinstance(pk, str):
            pks = [pk]
        elif isinstance(pk, list):
            pks = [str(x) for x in pk]
        else:
            pks = []
        tables[name] = {"attributes": cols, "primary_keys": pks}

    fks: List[Tuple[str, str, str, str]] = []
    for rel in schema.get("relationships") or []:
        if not isinstance(rel, dict):
            notes.append("skip_rel")
            continue
        child = str(rel.get("referencing_table") or "")
        parent = str(rel.get("referred_table") or rel.get("referenced_table") or "")
        ccol = str(rel.get("referencing_column") or "")
        pcol = str(rel.get("referred_column") or rel.get("referenced_column") or "")
        fks.append((child, ccol, parent, pcol))

    gold = tables_and_fks_to_ir(
        tables, fks, source="scribbledb", source_id=rid, fill_cardinality=True
    )
    return {
        "id": f"scribbledb:{corpus}:{rid}",
        "source": "scribbledb",
        "corpus": corpus,
        "level": row.get("level") or row.get("profile") or "",
        "text": str(row.get("nl_description") or ""),
        "gold": gold,
        "n_tables": len(tables),
        "n_fks": len(fks),
        "conversion_notes": notes,
        "schema_first": True,
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file, skipping blank lines."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows
