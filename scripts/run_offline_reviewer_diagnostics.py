#!/usr/bin/env python3
"""
Offline reviewer diagnostics (no LLM):

  - n_active per rule family (gold-activated evaluation oracle)
  - inventory-guard accept/reject 30/54 breakdown + mean Δ
  - gold vs inventory failure-list overlap on F drafts
  - cardinality gold-gap vs 1:N cues in published text
  - error-channel decision counts

Usage::
    cd Research/Codes
    python3 -u run_offline_reviewer_diagnostics.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.declarative_procedural import (
    score_procedural_application,
    score_procedural_from_inventory,
)
from eer.eval_methods.decomposed import score_decomposed
from eer.ir import BinaryRelationship
from eer.inventory_guard import apply_inventory_guard, classify_repair
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
STACK = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
)
SCALE = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "scale_afgi_cs_layman_openai_gpt-5.3-chat"
    / "cells"
    / "human_case_studies"
)
GUARD = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_and_rules"
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "offline_diagnostics"

RULES = [
    "pk_required",
    "mn_junction",
    "weak_identifying",
    "isa_constraints",
    "participation",
    "multivalued_attr",
    "composite_attr",
    "nary_rel",
]

# Surface cues that a published narrative likely states 1:N / many.
CARD_CUES = re.compile(
    r"\b(many|several|multiple|one or more|at least one|more than one|"
    r"one-to-many|1\s*:\s*n|1\s*to\s*many|each\s+\w+\s+(?:has|can have|may have))\b",
    re.I,
)


def score_struct(gold, pred) -> Dict[str, float]:
    dec = score_decomposed(pred, gold)
    proc = score_procedural_application(pred, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def fail_rules(proc: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for c in proc.get("checks") or []:
        if c.get("applied") is False and not c.get("skipped"):
            out.add(str(c.get("rule")))
    return out


def active_rules(proc: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for c in proc.get("checks") or []:
        if not c.get("skipped"):
            out.add(str(c.get("rule")))
    return out


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_text(rec, research: Path) -> str:
    for variant in ("human", "source", "technical"):
        try:
            t = rec.load_text(variant=variant) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    rid = rec.id
    for channel in ("human", "source", "technical"):
        p = research / "Dataset" / "texts" / channel / "case_studies" / f"{rid}.txt"
        if p.exists():
            t = p.read_text(encoding="utf-8")
            if t.strip():
                return t
    return ""


def gold_empty_card(gold) -> Tuple[int, int, int, int]:
    """Return n_binary, n_empty, n_binary2, n_binary2_empty."""
    n = empty = n2 = empty2 = 0
    for rel in gold.relationships:
        if not isinstance(rel, BinaryRelationship):
            continue
        n += 1
        if not rel.cardinality:
            empty += 1
        if len(rel.entities) == 2:
            n2 += 1
            if not rel.cardinality:
                empty2 += 1
    return n, empty, n2, empty2


def mean(xs: List[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    stack_cells = json.loads((STACK / "per_cell.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in stack_cells if r.get("ok")]

    n_active: Dict[str, int] = {r: 0 for r in RULES}
    fail_overlap_rows: List[Dict[str, Any]] = []
    card_rows: List[Dict[str, Any]] = []
    guard_rows: List[Dict[str, Any]] = []

    n_text_card_cue = 0
    n_gold_empty_and_cue = 0
    n_gold_any_empty = 0
    n_all_binary2_empty = 0
    n_all_binary2_empty_and_cue = 0
    n_binary2_any_empty = 0

    for rid in ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        gold = rec.to_graph()
        text = resolve_text(rec, RESEARCH)
        f_cell = load_json(SCALE / rid / "F_fact_direct.json")
        fev_cell = load_json(STACK / "cells" / f"{rid}.json")
        if not f_cell or not fev_cell:
            continue
        f_json = f_cell.get("predicted_json")
        fev_json = fev_cell.get("predicted_json_F_Q2")
        inv = f_cell.get("audited_inventory") or f_cell.get("inventory") or {}
        if not f_json or not fev_json:
            continue
        f_g = canonicalize_and_validate(f_json).graph
        fev_g = canonicalize_and_validate(fev_json).graph
        f_scores = score_struct(gold, f_g)
        fev_scores = score_struct(gold, fev_g)

        gold_proc_f = score_procedural_application(f_g, gold)
        inv_proc_f = score_procedural_from_inventory(f_g, inv)
        for rule in RULES:
            info = (gold_proc_f.get("by_rule") or {}).get(rule) or {}
            if not info.get("skipped"):
                n_active[rule] += 1

        g_fail = fail_rules(gold_proc_f)
        i_fail = fail_rules(inv_proc_f)
        g_act = active_rules(gold_proc_f)
        i_act = active_rules(inv_proc_f)
        fail_overlap_rows.append(
            {
                "id": rid,
                "gold_fail": sorted(g_fail),
                "inv_fail": sorted(i_fail),
                "gold_active": sorted(g_act),
                "inv_active": sorted(i_act),
                "fail_intersect": sorted(g_fail & i_fail),
                "fail_gold_only": sorted(g_fail - i_fail),
                "fail_inv_only": sorted(i_fail - g_fail),
                "same_fail_set": g_fail == i_fail,
            }
        )

        _chosen, acc, why, _rep = apply_inventory_guard(
            inv, f_g, fev_g, f_scores, fev_scores
        )
        lab = classify_repair(f_scores, fev_scores, acc)
        dn = fev_scores["node_f1"] - f_scores["node_f1"]
        de = fev_scores["edge_f1"] - f_scores["edge_f1"]
        dp = fev_scores["procedural"] - f_scores["procedural"]
        guard_rows.append(
            {
                "id": rid,
                "accepted": acc,
                "reason": why,
                "repair": lab,
                "delta_node": round(dn, 4),
                "delta_edge": round(de, 4),
                "delta_proc": round(dp, 4),
                "F": f_scores,
                "F_Q2": fev_scores,
            }
        )

        n_rel, n_empty, n2, n2_empty = gold_empty_card(gold)
        cue = bool(CARD_CUES.search(text or ""))
        if cue:
            n_text_card_cue += 1
        if n_empty:
            n_gold_any_empty += 1
        if n_empty and cue:
            n_gold_empty_and_cue += 1
        if n2_empty:
            n_binary2_any_empty += 1
        all_bin2_empty = n2 > 0 and n2_empty == n2
        if all_bin2_empty:
            n_all_binary2_empty += 1
            if cue:
                n_all_binary2_empty_and_cue += 1
        card_rows.append(
            {
                "id": rid,
                "n_binary_rels": n_rel,
                "n_empty_cardinality": n_empty,
                "n_binary2": n2,
                "n_binary2_empty": n2_empty,
                "all_binary2_empty": all_bin2_empty,
                "text_has_1n_cue": cue,
                "gold_incomplete": all_bin2_empty and cue,
            }
        )

    n = len(guard_rows)
    n_acc = sum(1 for r in guard_rows if r["accepted"])
    n_rej = n - n_acc
    repair_counts: Dict[str, int] = {}
    for r in guard_rows:
        repair_counts[r["repair"]] = repair_counts.get(r["repair"], 0) + 1

    acc_only = [r for r in guard_rows if r["accepted"]]
    all_chosen_node = [
        (r["F_Q2"]["node_f1"] if r["accepted"] else r["F"]["node_f1"]) for r in guard_rows
    ]
    all_chosen_edge = [
        (r["F_Q2"]["edge_f1"] if r["accepted"] else r["F"]["edge_f1"]) for r in guard_rows
    ]
    all_chosen_proc = [
        (r["F_Q2"]["procedural"] if r["accepted"] else r["F"]["procedural"]) for r in guard_rows
    ]

    n_same = sum(1 for r in fail_overlap_rows if r["same_fail_set"])
    n_gold_fail = sum(1 for r in fail_overlap_rows if r["gold_fail"])
    n_inv_fail = sum(1 for r in fail_overlap_rows if r["inv_fail"])
    # Jaccard over failure sets
    jacs = []
    for r in fail_overlap_rows:
        a, b = set(r["gold_fail"]), set(r["inv_fail"])
        if not a and not b:
            jacs.append(1.0)
        else:
            jacs.append(len(a & b) / len(a | b))

    summary = {
        "n": n,
        "n_active": n_active,
        "idle_families": [r for r, k in n_active.items() if k == 0],
        "guard": {
            "n_accept": n_acc,
            "n_reject": n_rej,
            "accept_rate": round(n_acc / n, 4) if n else 0.0,
            "repair_counts": repair_counts,
            "rejected_beneficial": repair_counts.get("rejected_beneficial", 0),
            "rejected_harmful": repair_counts.get("rejected_harmful", 0),
            "mean_delta_accepted": {
                "node": mean([r["delta_node"] for r in acc_only]),
                "edge": mean([r["delta_edge"] for r in acc_only]),
                "proc": mean([r["delta_proc"] for r in acc_only]),
            },
            "mean_delta_all_counterfactual": {
                "node": mean([r["delta_node"] for r in guard_rows]),
                "edge": mean([r["delta_edge"] for r in guard_rows]),
                "proc": mean([r["delta_proc"] for r in guard_rows]),
            },
            "deployable_means": {
                "node_f1": mean(all_chosen_node),
                "edge_f1": mean(all_chosen_edge),
                "procedural": mean(all_chosen_proc),
            },
        },
        "failure_overlap": {
            "n": len(fail_overlap_rows),
            "same_fail_set": n_same,
            "same_fail_rate": round(n_same / len(fail_overlap_rows), 4) if fail_overlap_rows else 0.0,
            "n_gold_has_fail": n_gold_fail,
            "n_inv_has_fail": n_inv_fail,
            "mean_jaccard": mean(jacs),
        },
        "cardinality_gap": {
            "n": len(card_rows),
            "n_gold_any_empty_cardinality": n_gold_any_empty,
            "n_binary2_any_empty": n_binary2_any_empty,
            "n_all_binary2_empty": n_all_binary2_empty,
            "n_text_1n_cue": n_text_card_cue,
            "n_gold_incomplete": n_all_binary2_empty_and_cue,
            "n_any_empty_and_cue": n_gold_empty_and_cue,
            "note": (
                "gold_incomplete = every 2-entity gold relationship has empty "
                "cardinality[] AND the published text has a 1:N cue. Mixed "
                "annotation (some cards filled) is not counted here. Do not "
                "treat empty gold cardinality as a diagnostic error."
            ),
        },
        "error_channels": {
            "explicit_missing": "node/edge miss when the published text names the construct",
            "explicit_invalid_encoding": "structure present but constraint family fails",
            "gold_incomplete": (
                f"{n_all_binary2_empty_and_cue}/{len(card_rows)} records where all "
                "2-entity gold relationships have empty cardinality[] but the text "
                "has a 1:N cue"
            ),
            "equivalent_encoding": "junction vs M:N binary; scored as pass if either form is present",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "guard_rows.json").write_text(json.dumps(guard_rows, indent=2), encoding="utf-8")
    (OUT / "failure_overlap.json").write_text(
        json.dumps(fail_overlap_rows, indent=2), encoding="utf-8"
    )
    (OUT / "cardinality_gap.json").write_text(json.dumps(card_rows, indent=2), encoding="utf-8")

    g = summary["guard"]
    fo = summary["failure_overlap"]
    cg = summary["cardinality_gap"]
    lines = [
        "# Offline reviewer diagnostics",
        "",
        f"n={n}",
        "",
        "## n_active (gold-activated evaluation oracle on F drafts)",
        "",
        "| Family | n_active |",
        "|--------|---------:|",
    ]
    for rule in RULES:
        lines.append(f"| {rule} | {n_active[rule]} |")
    lines += [
        "",
        f"Idle on this pin: {summary['idle_families']}",
        "",
        "## Inventory guard accept/reject",
        "",
        f"- accept {g['n_accept']}/{n} ({g['accept_rate']:.2f}); reject {g['n_reject']}/{n}",
        f"- repair labels: {g['repair_counts']}",
        f"- rejected_beneficial={g['rejected_beneficial']}, rejected_harmful={g['rejected_harmful']}",
        f"- mean Δ on accepted-only: node {g['mean_delta_accepted']['node']:+.3f} "
        f"edge {g['mean_delta_accepted']['edge']:+.3f} proc {g['mean_delta_accepted']['proc']:+.3f}",
        f"- mean Δ all (counterfactual refine): node {g['mean_delta_all_counterfactual']['node']:+.3f} "
        f"edge {g['mean_delta_all_counterfactual']['edge']:+.3f} "
        f"proc {g['mean_delta_all_counterfactual']['proc']:+.3f}",
        f"- deployable means (accept G' else keep F): "
        f"node {g['deployable_means']['node_f1']:.3f} "
        f"edge {g['deployable_means']['edge_f1']:.3f} "
        f"proc {g['deployable_means']['procedural']:.3f}",
        "",
        "## Gold vs inventory failure lists (F drafts, inference checker)",
        "",
        f"- same FAIL set on {fo['same_fail_set']}/{fo['n']} ({fo['same_fail_rate']:.2f})",
        f"- mean Jaccard {fo['mean_jaccard']:.3f}",
        f"- gold has ≥1 FAIL: {fo['n_gold_has_fail']}; inventory has ≥1 FAIL: {fo['n_inv_has_fail']}",
        "",
        "## Cardinality gold gap",
        "",
        f"- gold with any empty cardinality[]: {cg['n_gold_any_empty_cardinality']}/{cg['n']}",
        f"- 2-entity rels: any empty {cg.get('n_binary2_any_empty')}/{cg['n']}; "
        f"all empty {cg.get('n_all_binary2_empty')}/{cg['n']}",
        f"- published text with 1:N cue: {cg['n_text_1n_cue']}/{cg['n']}",
        f"- **gold-incomplete** (all 2-entity cards empty AND 1:N cue): "
        f"{cg['n_gold_incomplete']}/{cg['n']}",
        "",
        "Label: text-supported but gold-incomplete. Not diagnostic gold.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
