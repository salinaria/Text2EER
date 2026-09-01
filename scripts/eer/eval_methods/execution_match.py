"""
Challenge 2 — Execution match: compile diagram to SQL DDL and load in SQLite.

Penalizes syntactic errors and hard DB constraint violations (missing PK,
dangling FK references). Objective and hard to game.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, List, Tuple

from ..evaluator import compile_to_ddl
from ..ir import BinaryRelationship, EERGraph


def _safe_ident(name: str) -> str:
    """Sanitize identifier for SQLite."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name).strip()) or "unnamed"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _attr_name(attr: Any) -> str:
    """Attribute name from IR object, dict, or string."""
    if isinstance(attr, str):
        return attr
    if isinstance(attr, dict):
        return str(attr.get("name") or "")
    return str(getattr(attr, "name", "") or "")


def _attr_dtype(attr: Any) -> str:
    if isinstance(attr, dict):
        return str(attr.get("data_type") or "TEXT")
    return str(getattr(attr, "data_type", None) or "TEXT")


def graph_to_executable_ddl(graph: EERGraph) -> Tuple[str, List[str]]:
    """
    Build SQLite-executable DDL with proper FK clauses.

    Returns (ddl_script, warnings). More complete than evaluator.compile_to_ddl
    for execution testing (creates FKs inline, adds surrogate keys when missing
    only as warnings — missing PKs still fail compilability).
    """
    warnings: List[str] = []
    statements: List[str] = []
    entity_pks: Dict[str, List[str]] = {}

    for name, ent in graph.entities.items():
        tname = _safe_ident(name)
        cols: List[str] = []
        pks = [str(p) for p in (ent.primary_keys or [])]

        attr_names = {_attr_name(a) for a in ent.attributes}
        attr_names.discard("")
        for attr in ent.attributes:
            aname = _attr_name(attr)
            if not aname:
                continue
            dtype = _attr_dtype(attr)
            cols.append(f'  "{_safe_ident(aname)}" {dtype}')

        for pk in pks:
            if pk not in attr_names:
                cols.append(f'  "{_safe_ident(pk)}" TEXT')

        if not pks:
            warnings.append(f"Entity '{name}' has no primary key")
            # Still create table so we can measure partial executability
            if not cols:
                cols.append('  "_placeholder" TEXT')
            col_sql = ",\n".join(cols)
            statements.append(f'CREATE TABLE "{tname}" (\n{col_sql}\n);')
            entity_pks[name] = []
            continue

        pk_clause = ", ".join(f'"{_safe_ident(pk)}"' for pk in pks)
        col_sql = ",\n".join(cols) if cols else f'  "{_safe_ident(pks[0])}" TEXT'
        statements.append(
            f'CREATE TABLE "{tname}" (\n{col_sql},\n  PRIMARY KEY ({pk_clause})\n);'
        )
        entity_pks[name] = pks

    # Foreign keys from binary relationships (1:N → FK on N side)
    for rel in graph.relationships:
        if not isinstance(rel, BinaryRelationship) or len(rel.entities) != 2:
            continue
        e1, e2 = rel.entities
        if e1 not in graph.entities or e2 not in graph.entities:
            warnings.append(f"Relationship '{rel.name}' references missing entity")
            continue
        if not entity_pks.get(e1) or not entity_pks.get(e2):
            warnings.append(f"Relationship '{rel.name}': missing PKs for FK")
            continue

        cards = [c.upper() for c in rel.cardinality] if rel.cardinality else []
        # Prefer putting FK on the N side
        if len(cards) >= 2 and cards[0] in ("N", "M") and cards[1] == "1":
            fk_table, ref_table = e1, e2
        elif len(cards) >= 2 and cards[1] in ("N", "M") and cards[0] == "1":
            fk_table, ref_table = e2, e1
        else:
            fk_table, ref_table = e1, e2

        ref_pk = entity_pks[ref_table][0]
        fk_col = _safe_ident(f"{ref_table}_{ref_pk}")
        statements.append(
            f'ALTER TABLE "{_safe_ident(fk_table)}" '
            f'ADD COLUMN "{fk_col}" TEXT REFERENCES "{_safe_ident(ref_table)}" ("{_safe_ident(ref_pk)}");'
        )

    return "\n".join(statements), warnings


def score_execution_match(predicted: EERGraph) -> Dict[str, Any]:
    """
    Compile predicted diagram to DDL and attempt to load it into an in-memory
    SQLite database with foreign keys enforced.
    """
    # Soft compile check from existing helper
    soft_ok, soft_ddl, soft_errs = compile_to_ddl(predicted)

    ddl, warnings = graph_to_executable_ddl(predicted)
    errors: List[str] = list(soft_errs)
    tables_created = 0

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        # Execute statement-by-statement to collect partial success
        for stmt in ddl.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            try:
                conn.execute(stmt)
                if stmt.upper().startswith("CREATE TABLE"):
                    tables_created += 1
            except sqlite3.Error as exc:
                errors.append(f"{stmt[:80]}... → {exc}")
        executed_clean = len(errors) == 0 and tables_created > 0
    finally:
        conn.close()

    n_entities = len(predicted.entities)
    coverage = round(tables_created / n_entities, 4) if n_entities else 0.0

    return {
        "method": "execution_match",
        "soft_ddl_compilable": soft_ok,
        "executed_clean": executed_clean,
        "partial_execution": tables_created > 0,
        "tables_created": tables_created,
        "entity_table_coverage": coverage,
        "errors": errors[:20],
        "warnings": warnings[:20],
        "n_errors": len(errors),
        "execution_score": round(
            (1.0 if executed_clean else coverage * 0.5),
            4,
        ),
        "ddl_preview": ddl[:500],
    }
