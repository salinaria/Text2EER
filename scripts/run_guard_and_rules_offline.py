#!/usr/bin/env python3
"""
Offline gold-free guard comparison + expanded per-rule procedural table.

Reuses cached Raw / F / FEV predictions from the n=54 GPT stack and scale AFGI
cells. Applies:

  - gold τ=0 node/edge guard (as published)
  - inventory-preservation guard (gold-free)
  - no guard

Also re-scores procedural accuracy under the expanded rule families and
builds a per-family Raw / VTR / FEV table.

Usage::
    cd Research/Codes
    python3 -u run_guard_and_rules_offline.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.facts import extract_facts, _match_facts
from eer.inventory_guard import apply_inventory_guard, classify_repair
from eer.pipeline import canonicalize_and_validate
from eer.semantic_match import match_facts_semantic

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
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_and_rules"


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


def soft_scores(gold, pred_graph) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred_graph)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    f1 = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    m, _, _ = _match_facts(p, g)
    ep = len(m) / n_p if n_p else 0.0
    er = len(m) / n_g if n_g else 0.0
    ef1 = (2 * ep * er / (ep + er)) if (ep + er) else 0.0
    return {
        "soft_fact_f1": f1,
        "soft_precision": sp,
        "soft_recall": sr,
        "exact_fact_f1": ef1,
    }


def score_all(gold, pred_graph):
    # score_decomposed(predicted, gold) — F1 is order-sensitive for P/R though F1 matches.
    dec = score_decomposed(pred_graph, gold)
    proc = score_procedural_application(pred_graph, gold)
    out = {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }
    out.update(soft_scores(gold, pred_graph))
    return out, proc


def apply_gold_guard(
    draft_scores: Dict[str, float], refined_scores: Dict[str, float]
) -> Tuple[Dict[str, float], bool, str]:
    nd = refined_scores["node_f1"] - draft_scores["node_f1"]
    ed = refined_scores["edge_f1"] - draft_scores["edge_f1"]
    if nd < 0 or ed < 0:
        return (
            draft_scores,
            False,
            f"reject refine (Δnode={nd:+.3f}, Δedge={ed:+.3f})",
        )
    return refined_scores, True, f"accept refine (Δnode={nd:+.3f}, Δedge={ed:+.3f})"


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stack", default=str(STACK))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    stack = Path(args.stack)
    out_dir = Path(args.out)
    cells = json.loads((stack / "per_cell.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in cells if r.get("ok")]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    metrics = ["node_f1", "edge_f1", "procedural", "soft_fact_f1"]
    per_cell: List[Dict[str, Any]] = []
    rule_hits: Dict[str, Dict[str, List[int]]] = {
        rule: {"A": [], "A_Q2": [], "F_Q2": [], "active": []} for rule in RULES
    }

    for rid in ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        try:
            gold = rec.to_graph()
        except Exception as exc:
            print(f"[skip] {rid} gold: {exc}")
            continue

        a_cell = load_json(SCALE / rid / "A_raw.json")
        f_cell = load_json(SCALE / rid / "F_fact_direct.json")
        fev_cell = load_json(stack / "cells" / f"{rid}.json")
        if not a_cell or not f_cell or not fev_cell:
            print(f"[skip] {rid} missing cells")
            continue

        a_json = a_cell.get("predicted_json")
        f_json = f_cell.get("predicted_json")
        fev_json = fev_cell.get("predicted_json_F_Q2")
        inv = f_cell.get("audited_inventory") or f_cell.get("inventory") or {}
        if not a_json or not f_json or not fev_json:
            print(f"[skip] {rid} missing predicted_json")
            continue

        a_g = canonicalize_and_validate(a_json).graph
        f_g = canonicalize_and_validate(f_json).graph
        fev_g = canonicalize_and_validate(fev_json).graph

        a_scores, a_proc = score_all(gold, a_g)
        f_scores, f_proc = score_all(gold, f_g)
        # Unguarded refine scores from stack cells when present; else re-score FEV graph
        # For A_Q2 we need refined graph — reconstruct from stack scores if no json.
        # Stack stores F_Q2 json only; A_Q2 refined json is not always saved.
        # Use cached stack scores for A_Q2 means, but for per-rule we rescore available graphs.
        fev_raw_scores, fev_proc = score_all(gold, fev_g)

        # Approximate A_Q2 graph: if refine_meta says skipped, use A; else we only have scores.
        a_q2_cached = (fev_cell.get("scores") or {}).get("A_Q2_raw") or (
            fev_cell.get("scores") or {}
        ).get("A_Q2")
        a_q2_raw_scores = dict(a_q2_cached) if a_q2_cached else dict(a_scores)

        # Inventory guard needs draft F vs refined FEV graphs
        gold_chosen, gold_acc, gold_why = apply_gold_guard(f_scores, fev_raw_scores)
        inv_chosen, inv_acc, inv_why, inv_report = apply_inventory_guard(
            inv, f_g, fev_g, f_scores, fev_raw_scores
        )
        none_chosen = fev_raw_scores

        repair_gold = classify_repair(f_scores, fev_raw_scores, gold_acc)
        repair_inv = classify_repair(f_scores, fev_raw_scores, inv_acc)
        repair_none = classify_repair(f_scores, fev_raw_scores, True)

        # Per-rule: A draft, F draft as VTR proxy baseline, FEV refined
        # Also try to get A_Q2 from cached stack procedural only for overall.
        for rule in RULES:
            for arm, proc in (("A", a_proc), ("F_Q2", fev_proc)):
                info = (proc.get("by_rule") or {}).get(rule) or {}
                if info.get("skipped"):
                    continue
                rule_hits[rule]["active"].append(1)
                rule_hits[rule][arm].append(1 if info.get("applied") else 0)
            # VTR ≈ A_Q2: use F draft checks as mid; better: score A against expanded
            # For VTR column use A_Q2 cached overall only; per-rule use F draft as
            # "inventory before refine" and also score A_Q2 if we can recover graph.
            # Use F (inventory draft) as pre-refine and mark as VTR_draft separately.
            info_f = (f_proc.get("by_rule") or {}).get(rule) or {}
            if not info_f.get("skipped"):
                rule_hits[rule].setdefault("F", [])
                rule_hits[rule]["F"].append(1 if info_f.get("applied") else 0)

        # For VTR column use stack A_Q2 overall later; store per-rule from A and FEV
        # additionally score A_Q2 if predicted available in refine path — not available.
        # Approximate VTR per-rule via A_Q2_raw scores only at aggregate.

        row = {
            "id": rid,
            "ok": True,
            "scores": {
                "A": a_scores,
                "F": f_scores,
                "F_Q2_raw": fev_raw_scores,
                "guard_gold": gold_chosen,
                "guard_inventory": inv_chosen,
                "guard_none": none_chosen,
                "A_Q2_cached": a_q2_raw_scores,
            },
            "guard": {
                "gold": {"accepted": gold_acc, "reason": gold_why, "repair": repair_gold},
                "inventory": {
                    "accepted": inv_acc,
                    "reason": inv_why,
                    "repair": repair_inv,
                    "report": {
                        k: inv_report[k]
                        for k in (
                            "deleted_entities",
                            "deleted_relationships",
                            "introduced_entities",
                            "introduced_relationships",
                            "entity_churn",
                            "relationship_churn",
                        )
                        if k in inv_report
                    },
                },
                "none": {"accepted": True, "repair": repair_none},
            },
            "proc_by_rule": {
                "A": a_proc.get("by_rule"),
                "F": f_proc.get("by_rule"),
                "F_Q2": fev_proc.get("by_rule"),
            },
        }
        per_cell.append(row)
        print(
            f"  {rid}: gold_acc={gold_acc} inv_acc={inv_acc} "
            f"FEV node={fev_raw_scores['node_f1']:.3f} proc={fev_raw_scores['procedural']:.3f}",
            flush=True,
        )

    # Aggregates
    arms = ["A", "F", "F_Q2_raw", "guard_gold", "guard_inventory", "guard_none"]
    means = {
        a: mean_of([r["scores"][a] for r in per_cell if a in r["scores"]], metrics)
        for a in arms
    }

    repair_counts = {
        policy: {}
        for policy in ("gold", "inventory", "none")
    }
    accept_rates = {}
    for policy in ("gold", "inventory", "none"):
        labels = [r["guard"][policy]["repair"] for r in per_cell]
        for lab in labels:
            repair_counts[policy][lab] = repair_counts[policy].get(lab, 0) + 1
        accepts = [r["guard"][policy]["accepted"] for r in per_cell]
        accept_rates[policy] = {
            "n_accept": sum(1 for x in accepts if x),
            "n": len(accepts),
            "rate": round(sum(1 for x in accepts if x) / len(accepts), 4) if accepts else 0.0,
        }

    # Per-rule table: accuracy among active cases
    rule_table = {}
    for rule in RULES:
        entry: Dict[str, Any] = {}
        for arm in ("A", "F", "F_Q2"):
            xs = rule_hits[rule].get(arm) or []
            entry[arm] = {
                "n_active": len(xs),
                "accuracy": round(sum(xs) / len(xs), 4) if xs else None,
            }
        # Also count how many records activate the rule from gold perspective via A checks
        n_act = 0
        for r in per_cell:
            info = ((r.get("proc_by_rule") or {}).get("A") or {}).get(rule) or {}
            if not info.get("skipped"):
                n_act += 1
        entry["n_records_active"] = n_act
        rule_table[rule] = entry

    summary = {
        "n": len(per_cell),
        "means": means,
        "accept_rates": accept_rates,
        "repair_counts": repair_counts,
        "rule_table": rule_table,
        "delta_guard_vs_A": {
            g: {
                k: round(means[g][k] - means["A"][k], 4)
                for k in metrics
                if k in means[g] and k in means["A"]
            }
            for g in ("guard_gold", "guard_inventory", "guard_none")
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_cell.json").write_text(
        json.dumps(per_cell, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Guard comparison + expanded procedural rules (offline)",
        "",
        f"n={summary['n']}",
        "",
        "## Guard policies on FEV refine (F draft → F_Q2)",
        "",
        "| Policy | Accept rate | Node | Edge | Proc |",
        "|--------|------------:|-----:|-----:|-----:|",
    ]
    for policy, key in (
        ("gold F1 τ=0", "guard_gold"),
        ("inventory", "guard_inventory"),
        ("none", "guard_none"),
    ):
        m = means[key]
        ar = accept_rates[key.replace("guard_", "")] if key.startswith("guard_") else {}
        # map
        pk = {"guard_gold": "gold", "guard_inventory": "inventory", "guard_none": "none"}[key]
        ar = accept_rates[pk]
        lines.append(
            f"| {policy} | {ar['n_accept']}/{ar['n']} ({ar['rate']:.2f}) | "
            f"{m['node_f1']:.3f} | {m['edge_f1']:.3f} | {m['procedural']:.3f} |"
        )
    lines += ["", "### Repair labels", ""]
    for policy, counts in repair_counts.items():
        lines.append(f"- **{policy}**: {counts}")
    lines += [
        "",
        "## Per-rule family accuracy (active cases only)",
        "",
        "| Rule family | n active | Raw (A) | Inventory (F) | FEV (F_Q2) |",
        "|-------------|---------:|--------:|--------------:|-----------:|",
    ]
    for rule in RULES:
        e = rule_table[rule]
        def fmt(arm):
            a = e[arm]["accuracy"]
            n = e[arm]["n_active"]
            return "—" if a is None else f"{a:.3f} (n={n})"
        lines.append(
            f"| {rule} | {e['n_records_active']} | {fmt('A')} | {fmt('F')} | {fmt('F_Q2')} |"
        )
    lines += [
        "",
        "Baselines: A node={:.3f} edge={:.3f} proc={:.3f}".format(
            means["A"]["node_f1"], means["A"]["edge_f1"], means["A"]["procedural"]
        ),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
