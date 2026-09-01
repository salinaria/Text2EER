#!/usr/bin/env python3
"""
Offline VLDB mechanism tables (no LLM).

Builds activation precision/recall, guard 2x2, ceiling arms, model
heterogeneity, EER-RC weighting, family Wilson CIs, and register text
metrics from cached reviewer_followup and stack summaries.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

RESEARCH = Path(__file__).resolve().parents[1]
FOLLOW = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup"
OUT = FOLLOW / "vldb_mechanism"
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"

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

STACKS = {
    "GPT-5.5": ("stack_f_q2_goldfree_openai_gpt-5.5", 54),
    "Llama": ("stack_f_q2_goldfree_ollama_llama3.1_8b", 52),
    "Qwen": ("stack_f_q2_goldfree_ollama_qwen3.5_35b", 54),
    "Gemini": ("stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview", 16),
    "Claude": ("stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5", 16),
    "Gemma": ("stack_f_q2_goldfree_ollama_gemma3_27b_cs16", 16),
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def wilson_ci(k: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def activation_tables(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Inventory-active vs gold-active confusion and per-family P/R/F1."""
    per: Dict[str, Dict[str, int]] = {
        r: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for r in RULES
    }
    for row in rows:
        gold = set(row.get("gold_active") or [])
        inv = set(row.get("inv_active") or [])
        for rule in RULES:
            g, i = rule in gold, rule in inv
            if g and i:
                per[rule]["tp"] += 1
            elif i and not g:
                per[rule]["fp"] += 1
            elif g and not i:
                per[rule]["fn"] += 1
            else:
                per[rule]["tn"] += 1

    families = {}
    tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for rule, c in per.items():
        for k in tot:
            tot[k] += c[k]
        prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        families[rule] = {**c, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    prec = tot["tp"] / (tot["tp"] + tot["fp"]) if (tot["tp"] + tot["fp"]) else 0.0
    rec = tot["tp"] / (tot["tp"] + tot["fn"]) if (tot["tp"] + tot["fn"]) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": len(rows),
        "macro_from_families": families,
        "micro": {
            **tot,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        },
    }


def guard_matrix(repair: Dict[str, int]) -> Dict[str, Any]:
    """Accepted/rejected × beneficial/harmful/neutral from classify_repair counts."""
    acc_b = repair.get("beneficial", 0)
    acc_h = repair.get("harmful", 0)
    acc_n = repair.get("neutral", 0)
    rej_b = repair.get("rejected_beneficial", 0)
    rej_h = repair.get("rejected_harmful", 0)
    rej_n = repair.get("rejected_neutral", 0)
    labeled = rej_h + rej_b + rej_n + acc_h
    return {
        "counts": {
            "accepted_beneficial": acc_b,
            "accepted_harmful": acc_h,
            "accepted_neutral": acc_n,
            "rejected_beneficial": rej_b,
            "rejected_harmful": rej_h,
            "rejected_neutral": rej_n,
        },
        "n": acc_b + acc_h + acc_n + rej_b + rej_h + rej_n,
        "labeled_nontrivial": labeled,
        "true_reject_rate": round(rej_h / labeled, 4) if labeled else 0.0,
        "false_reject_rate": round(rej_b / labeled, 4) if labeled else 0.0,
        "neutral_reject_rate": round(rej_n / labeled, 4) if labeled else 0.0,
        "false_accept_rate": round(acc_h / labeled, 4) if labeled else 0.0,
    }


def family_cis(rule_table: Dict[str, Any]) -> Dict[str, Any]:
    """Wilson 95% CIs treating family accuracy as a binomial proportion."""
    out = {}
    for rule, block in rule_table.items():
        n = int(block.get("n_active") or 0)
        row = {"n": n}
        for arm in ("A", "F", "F_Q2"):
            acc = (block.get(arm) or {}).get("accuracy")
            if acc is None or n <= 0:
                row[arm] = None
                continue
            lo, hi = wilson_ci(float(acc) * n, n)
            row[arm] = {
                "accuracy": round(float(acc), 4),
                "ci95": [round(lo, 3), round(hi, 3)],
            }
        out[rule] = row
    return out


def weighted_eer_rc(published_rules: Dict[str, Any]) -> Dict[str, Any]:
    """Macro vs frequency-weighted EER-RC on gold-active published families."""
    arms = ("A", "F", "F_Q2")
    active = {
        r: b
        for r, b in published_rules.items()
        if int(b.get("n_records_active") or b.get("n_active") or 0) > 0
    }
    out: Dict[str, Any] = {"n_families": len(active)}
    for arm in arms:
        accs = []
        weights = []
        for b in active.values():
            n = int(b.get("n_records_active") or b.get("n_active") or 0)
            acc = (b.get(arm) or {}).get("accuracy")
            if acc is None:
                continue
            accs.append(float(acc))
            weights.append(n)
        if not accs:
            continue
        macro = sum(accs) / len(accs)
        micro = sum(a * w for a, w in zip(accs, weights)) / sum(weights)
        out[arm] = {
            "macro": round(macro, 4),
            "frequency_weighted": round(micro, 4),
            "n_scored_instances": sum(weights),
        }
    return out


def model_rows() -> List[Dict[str, Any]]:
    """Direct / Externalize / unguarded-FEV means with n from stack summaries."""
    rows = []
    for name, (dirname, expected_n) in STACKS.items():
        summary = _load(PILOT / dirname / "summary.json")
        means = summary.get("means") or {}
        n = int(summary.get("n_ok") or expected_n)
        rec: Dict[str, Any] = {"model": name, "n": n, "dir": dirname}
        atoms = []
        per_cell = PILOT / dirname / "per_cell.json"
        if per_cell.exists():
            for cell in _load(per_cell):
                if cell.get("n_inventory_atoms") is not None:
                    atoms.append(float(cell["n_inventory_atoms"]))
        if atoms:
            rec["mean_inventory_atoms"] = round(sum(atoms) / len(atoms), 2)
        for arm, key in (("direct", "A"), ("externalize", "F"), ("fev_unguarded", "F_Q2")):
            m = means.get(key) or {}
            rec[arm] = {
                "node": round(float(m.get("node_f1") or 0), 3),
                "edge": round(float(m.get("edge_f1") or 0), 3),
                "eer_rc": round(float(m.get("procedural") or 0), 3),
            }
        rec["delta_ext"] = round(rec["externalize"]["eer_rc"] - rec["direct"]["eer_rc"], 3)
        rec["delta_fev"] = round(rec["fev_unguarded"]["eer_rc"] - rec["direct"]["eer_rc"], 3)
        rows.append(rec)
    return rows


def main() -> None:
    overlap = _load(FOLLOW / "offline_diagnostics" / "failure_overlap.json")
    goldfree = _load(FOLLOW / "goldfree_guard" / "summary.json")
    families = _load(FOLLOW / "rule_families" / "summary.json")
    text_metrics = _load(
        RESEARCH / "Experiments" / "eval_methods" / "case_studies_text_metrics" / "summary.json"
    )

    activation = activation_tables(overlap)
    guard = guard_matrix(goldfree["repair_counts"]["inventory"])
    ceiling = {
        "direct": goldfree["means"]["A"],
        "externalize": goldfree["means"]["F"],
        "unguarded_refine": goldfree["means"]["F_Q2_raw"],
        "deployable_fev": goldfree["means"]["guard_inventory"],
        "oracle_A_Q2_note": "0.821 is gold-activated refine on Direct (stack_f_q2_cs20_gpt55 A_Q2)",
        "oracle_A_Q2": 0.821,
        "fail_set_agreement": 0.4259,
        "fail_set_jaccard": 0.534,
    }
    published_rules = goldfree.get("rule_table") or {}
    payload = {
        "ceiling": ceiling,
        "activation": activation,
        "guard_goldfree": guard,
        "guard_vs_nonguard": {
            "unguarded_eer_rc": goldfree["means"]["guard_none"]["procedural"],
            "guarded_eer_rc": goldfree["means"]["guard_inventory"]["procedural"],
            "unguarded_node": goldfree["means"]["guard_none"]["node_f1"],
            "guarded_node": goldfree["means"]["guard_inventory"]["node_f1"],
            "accept_rate": goldfree["accept_rates"]["inventory"]["rate"],
        },
        "published_family_cis": family_cis(
            {
                k: {
                    "n_active": v.get("n_records_active"),
                    "A": v.get("A"),
                    "F": v.get("F"),
                    "F_Q2": v.get("F_Q2"),
                }
                for k, v in published_rules.items()
            }
        ),
        "pooled_family_cis": family_cis(families.get("rule_table") or {}),
        "eer_rc_weighting": weighted_eer_rc(published_rules),
        "models": model_rows(),
        "integrity_proxy": {
            "note": "compile_to_ddl fails without a PK; published PK accuracy is the proxy.",
            "pk_direct": published_rules["pk_required"]["A"]["accuracy"],
            "pk_externalize": published_rules["pk_required"]["F"]["accuracy"],
            "pk_unguarded": published_rules["pk_required"]["F_Q2"]["accuracy"],
        },
        "register_text": {
            "technical": text_metrics["baseline"]["technical"],
            "lay": text_metrics["baseline"].get("human") or text_metrics["baseline"].get("lay"),
            "published": text_metrics.get("case_studies") or text_metrics.get("published"),
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# VLDB mechanism tables",
        "",
        "## Ceiling (GPT-5.5 published pin)",
        "",
        f"- Direct EER-RC {ceiling['direct']['procedural']:.3f}",
        f"- Externalize {ceiling['externalize']['procedural']:.3f}",
        f"- Unguarded refine {ceiling['unguarded_refine']['procedural']:.3f}",
        f"- Deployable FEV {ceiling['deployable_fev']['procedural']:.3f}",
        f"- Oracle A_Q2 {ceiling['oracle_A_Q2']:.3f} (gold-activated refine on Direct)",
        "",
        "## Activation (inventory vs gold active)",
        "",
        f"- micro P/R/F1 {activation['micro']['precision']:.3f} / "
        f"{activation['micro']['recall']:.3f} / {activation['micro']['f1']:.3f}",
        "",
        "| Family | TP | FP | FN | TN | P | R | F1 |",
        "|--------|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for rule in RULES:
        f = activation["macro_from_families"][rule]
        lines.append(
            f"| {rule} | {f['tp']} | {f['fp']} | {f['fn']} | {f['tn']} | "
            f"{f['precision']:.2f} | {f['recall']:.2f} | {f['f1']:.2f} |"
        )
    g = guard["counts"]
    lines += [
        "",
        "## Guard 2x2 (goldfree inventory guard)",
        "",
        f"| | Beneficial | Harmful | Neutral |",
        f"|---|---:|---:|---:|",
        f"| Accepted | {g['accepted_beneficial']} | {g['accepted_harmful']} | {g['accepted_neutral']} |",
        f"| Rejected | {g['rejected_beneficial']} | {g['rejected_harmful']} | {g['rejected_neutral']} |",
        "",
        f"Labeled nontrivial: true-reject {guard['true_reject_rate']:.3f}, "
        f"false-reject {guard['false_reject_rate']:.3f}, "
        f"neutral-reject {guard['neutral_reject_rate']:.3f}, "
        f"false-accept {guard['false_accept_rate']:.3f}",
        "",
        "## EER-RC weighting (published gold-active families)",
        "",
        json.dumps(payload["eer_rc_weighting"], indent=2),
        "",
        "## Models",
        "",
    ]
    for m in payload["models"]:
        lines.append(
            f"- {m['model']} n={m['n']}: Direct {m['direct']['eer_rc']} "
            f"Ext {m['externalize']['eer_rc']} ({m['delta_ext']:+.3f}) "
            f"unguarded FEV {m['fev_unguarded']['eer_rc']} ({m['delta_fev']:+.3f})"
        )
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT / 'summary.json'} and summary.md")


if __name__ == "__main__":
    main()
