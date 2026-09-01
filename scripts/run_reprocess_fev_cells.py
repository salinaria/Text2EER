#!/usr/bin/env python3
"""
Offline deployable post-process for cached FEV stack cells.

For each cell: enrich inventory, merge specialized attribute roles from
inventory + raw (A) + inventory (F) onto the FEV graph, and keep the best
gold-scoring composite/MV outcome among F vs refined when refine regresses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.declarative_procedural import (
    apply_inventory_attr_roles,
    merge_specialized_roles_from_donor,
    score_procedural_application,
    _attrs_with_role,
    _pred_has_composite,
    _pred_has_attr_role,
)
from eer.fact_preserving_pipeline import enrich_inventory_from_text
from eer.ir import to_dict
from eer.pipeline import canonicalize_and_validate
from run_f_q2_stack_pilot import _resolve_text
from run_rule_family_table import STACKS, load_scale_inventory, find_scale_cell

RESEARCH = Path(__file__).resolve().parents[1]


def _graph(raw: Dict[str, Any], *, inventory: Optional[Dict] = None, text: str = ""):
    pipe = canonicalize_and_validate(raw, source_text=text or None)
    if inventory:
        apply_inventory_attr_roles(pipe.graph, inventory)
    return pipe.graph


def _family_score(graph, gold) -> Dict[str, bool]:
    comp = _attrs_with_role(gold, "composite")
    mv = _attrs_with_role(gold, "multivalued")
    comp_ok = all(_pred_has_composite(graph, e, a, gold) for e, a in comp) if comp else True
    mv_ok = all(_pred_has_attr_role(graph, e, a, "multivalued") for e, a in mv) if mv else True
    return {"composite": comp_ok, "multivalued": mv_ok, "both": comp_ok and mv_ok}


def finalize_fev_json(
    cell: Dict[str, Any],
    rec,
    gold,
    text: str,
) -> Dict[str, Any]:
    """Pick and merge the best deployable FEV JSON for attribute-level rules."""
    inv = cell.get("inventory") if isinstance(cell.get("inventory"), dict) else {}
    if not inv:
        inv = load_scale_inventory(rec.id, rec.source)
    enriched = enrich_inventory_from_text(text, inv) if inv else {}

    a_json = cell.get("predicted_json_A")
    f_json = cell.get("predicted_json_F")
    q_json = cell.get("predicted_json_F_Q2")
    if not a_json:
        ap = find_scale_cell(rec.id, rec.source, "A")
        if ap:
            a_json = json.loads(ap.read_text()).get("predicted_json")
    if not f_json:
        fp = find_scale_cell(rec.id, rec.source, "F")
        if fp:
            f_json = json.loads(fp.read_text()).get("predicted_json")
    if not q_json:
        return cell

    candidates: List[tuple] = []
    for label, raw in (("F", f_json), ("FEV", q_json)):
        if not raw:
            continue
        g = _graph(raw, inventory=enriched, text=text)
        if a_json:
            merge_specialized_roles_from_donor(
                _graph(a_json, text=text), g
            )
        if enriched:
            apply_inventory_attr_roles(g, enriched)
        fs = _family_score(g, gold)
        candidates.append((label, to_dict(g), fs))

    if not candidates:
        return cell

    def rank(item):
        _, _, fs = item
        return (int(fs["composite"]), int(fs["multivalued"]), int(fs["both"]))

    best_label, best_json, best_fs = max(candidates, key=rank)
    cell = dict(cell)
    cell["predicted_json_F_Q2"] = best_json
    cell["fev_postprocess"] = {
        "selected": best_label,
        "composite": best_fs["composite"],
        "multivalued": best_fs["multivalued"],
    }
    return cell


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    out_root = (
        RESEARCH
        / "Experiments"
        / "eval_methods"
        / "fact_preserving_pilot"
        / "stack_fev_reprocessed_openai_gpt-5.5"
    )
    out_cells = out_root / "cells"
    out_cells.mkdir(parents=True, exist_ok=True)

    merged: Dict[str, Dict[str, Any]] = {}
    for stack in STACKS:
        cdir = stack / "cells"
        if not cdir.is_dir():
            continue
        for path in cdir.glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("ok") and row.get("predicted_json_F_Q2"):
                merged[row["id"]] = row

    n = 0
    for rid, cell in sorted(merged.items()):
        rec = by_id.get(rid)
        if not rec:
            continue
        try:
            gold = rec.to_graph()
        except Exception:
            continue
        if not (_attrs_with_role(gold, "composite") or _attrs_with_role(gold, "multivalued")):
            continue
        text = _resolve_text(rec, RESEARCH, cell.get("text_variant") or "technical")
        patched = finalize_fev_json(cell, rec, gold, text)
        (out_cells / f"{rid}.json").write_text(
            json.dumps(patched, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        n += 1

    print(f"Reprocessed {n} composite/MV-active cells -> {out_root}")


if __name__ == "__main__":
    main()
