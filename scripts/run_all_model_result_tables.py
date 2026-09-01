#!/usr/bin/env python3
"""Offline per-model family / activation / guard rates. No LLM."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.declarative_procedural import (
    score_procedural_application,
    score_procedural_from_inventory,
)
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
FOLLOW = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup"
OUT = FOLLOW / "all_model_result_tables"

RULES = [
    "pk_required",
    "mn_junction",
    "weak_identifying",
    "nary_rel",
    "isa_constraints",
    "participation",
    "multivalued_attr",
    "composite_attr",
]
LABEL = {
    "pk_required": "PK",
    "mn_junction": "M:N",
    "weak_identifying": "Weak ID",
    "nary_rel": "N-ary",
    "isa_constraints": "ISA",
    "participation": "Particip.",
    "multivalued_attr": "MV",
    "composite_attr": "Composite",
}

CELL_STACKS = {
    "Qwen": PILOT / "stack_f_q2_goldfree_ollama_qwen3.5_35b",
    "Gemini": PILOT / "stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview",
    "Claude": PILOT / "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5",
    "Gemma": PILOT / "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# Shared 16-id published-pin pilot cohort (matches tab:eer_elements for partial backbones).
CS16_IDS = {
    r["id"]
    for r in _load(PILOT / "stack_f_q2_goldfree_ollama_gemma3_27b_cs16" / "per_cell.json")
    if r.get("ok")
}
CS16_FILTER_MODELS = {"Gemini", "Claude", "Gemma"}


def _family_acc(gold, pred) -> Dict[str, Optional[float]]:
    proc = score_procedural_application(pred, gold)
    out: Dict[str, Optional[float]] = {}
    for rule in RULES:
        info = (proc.get("by_rule") or {}).get(rule) or {}
        if info.get("skipped"):
            out[rule] = None
        else:
            out[rule] = 1.0 if info.get("applied") else 0.0
    return out


def _mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def score_cell_stack(
    name: str,
    stack: Path,
    records: Dict[str, Any],
    id_filter: Optional[set] = None,
) -> Dict[str, Any]:
    cells = sorted((stack / "cells").glob("*.json"))
    fam: Dict[str, Dict[str, List[float]]] = {
        r: {"A": [], "F": [], "F_Q2": []} for r in RULES
    }
    act = {r: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for r in RULES}
    guard = {"acc_b": 0, "acc_h": 0, "acc_n": 0, "rej_b": 0, "rej_h": 0, "rej_n": 0}
    n_ok = 0
    for path in cells:
        row = _load(path)
        if not row.get("ok"):
            continue
        if id_filter is not None and row["id"] not in id_filter:
            continue
        rec = records.get(row["id"])
        if rec is None:
            continue
        gold = rec.to_graph()
        n_ok += 1
        graphs = {}
        for arm, key in (("A", "predicted_json_A"), ("F", "predicted_json_F"), ("F_Q2", "predicted_json_F_Q2")):
            raw = row.get(key)
            if not raw:
                continue
            graphs[arm] = canonicalize_and_validate(raw).graph
            acc = _family_acc(gold, graphs[arm])
            for rule, v in acc.items():
                if v is not None:
                    fam[rule][arm].append(v)
        inv = row.get("inventory")
        f_g = graphs.get("F")
        if isinstance(inv, dict) and inv and f_g is not None:
            gold_act = {
                r
                for r, info in (score_procedural_application(f_g, gold).get("by_rule") or {}).items()
                if not info.get("skipped")
            }
            inv_act = {
                r
                for r, info in (score_procedural_from_inventory(f_g, inv).get("by_rule") or {}).items()
                if not info.get("skipped")
            }
            for rule in RULES:
                g, i = rule in gold_act, rule in inv_act
                if g and i:
                    act[rule]["tp"] += 1
                elif i and not g:
                    act[rule]["fp"] += 1
                elif g and not i:
                    act[rule]["fn"] += 1
                else:
                    act[rule]["tn"] += 1
        meta = ((row.get("refine_meta") or {}).get("F_Q2") or {})
        accepted = meta.get("guard_accepted")
        a = (row.get("scores") or {}).get("A") or {}
        f = (row.get("scores") or {}).get("F") or {}
        raw = (row.get("scores") or {}).get("F_Q2_raw") or (row.get("scores") or {}).get("F_Q2") or {}
        if accepted is not None and a and raw:
            node_lift = float(raw.get("node_f1") or 0) - float(f.get("node_f1") or 0)
            rc_lift = float(raw.get("procedural") or 0) - float(f.get("procedural") or 0)
            beneficial = rc_lift > 1e-6 and node_lift >= -1e-6
            harmful = node_lift < -1e-6 or (rc_lift < -1e-6 and node_lift <= 1e-6)
            if accepted:
                if beneficial:
                    guard["acc_b"] += 1
                elif harmful:
                    guard["acc_h"] += 1
                else:
                    guard["acc_n"] += 1
            else:
                if beneficial:
                    guard["rej_b"] += 1
                elif harmful:
                    guard["rej_h"] += 1
                else:
                    guard["rej_n"] += 1

    families = {}
    for rule in RULES:
        families[rule] = {
            arm: _mean(fam[rule][arm]) for arm in ("A", "F", "F_Q2")
        }
    families_pr = {}
    tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for rule, c in act.items():
        for k in tot:
            tot[k] += c[k]
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else None
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else None
        f1 = (2 * p * r / (p + r)) if (p and r) else (0.0 if p == 0 or r == 0 else None)
        families_pr[rule] = {
            "P": None if p is None else round(p, 2),
            "R": None if r is None else round(r, 2),
            "F1": None if f1 is None else round(f1, 2),
        }
    mp = tot["tp"] / (tot["tp"] + tot["fp"]) if (tot["tp"] + tot["fp"]) else 0.0
    mr = tot["tp"] / (tot["tp"] + tot["fn"]) if (tot["tp"] + tot["fn"]) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    gb = guard["acc_b"] + guard["rej_b"]
    gh = guard["acc_h"] + guard["rej_h"]
    gn = guard["acc_n"] + guard["rej_n"]
    def pct(num, den):
        return None if den == 0 else round(100.0 * num / den, 1)
    return {
        "source": str(stack.name),
        "families": families,
        "activation": {
            "per_family": families_pr,
            "micro": {"P": round(mp, 2), "R": round(mr, 2), "F1": round(mf1, 2)},
        },
        "guard_pct": {
            "accepted_beneficial": pct(guard["acc_b"], gb),
            "rejected_beneficial": pct(guard["rej_b"], gb),
            "accepted_harmful": pct(guard["acc_h"], gh),
            "rejected_harmful": pct(guard["rej_h"], gh),
            "accepted_neutral": pct(guard["acc_n"], gn),
            "rejected_neutral": pct(guard["rej_n"], gn),
        },
    }


def from_guard_summary(path: Path) -> Dict[str, Any]:
    d = _load(path)
    families = {}
    for rule in RULES:
        block = (d.get("rule_table") or {}).get(rule) or {}
        families[rule] = {
            "A": (block.get("A") or {}).get("accuracy"),
            "F": (block.get("F") or {}).get("accuracy"),
            "F_Q2": (block.get("F_Q2") or {}).get("accuracy"),
        }
    rc = (d.get("repair_counts") or {}).get("inventory") or {}
    gb = rc.get("beneficial", 0) + rc.get("rejected_beneficial", 0)
    gh = rc.get("harmful", 0) + rc.get("rejected_harmful", 0)
    gn = rc.get("neutral", 0) + rc.get("rejected_neutral", 0)
    def pct(num, den):
        return None if den == 0 else round(100.0 * num / den, 1)
    return {
        "source": str(path),
        "families": families,
        "guard_pct": {
            "accepted_beneficial": pct(rc.get("beneficial", 0), gb),
            "rejected_beneficial": pct(rc.get("rejected_beneficial", 0), gb),
            "accepted_harmful": pct(rc.get("harmful", 0), gh),
            "rejected_harmful": pct(rc.get("rejected_harmful", 0), gh),
            "accepted_neutral": pct(rc.get("neutral", 0), gn),
            "rejected_neutral": pct(rc.get("rejected_neutral", 0), gn),
        },
    }


def gpt_activation_from_vldb() -> Dict[str, Any]:
    d = _load(FOLLOW / "vldb_mechanism" / "summary.json")
    fam = {}
    for rule, c in (d.get("activation") or {}).get("macro_from_families", {}).items():
        p, r, f1 = c.get("precision"), c.get("recall"), c.get("f1")
        fam[rule] = {
            "P": None if p is None else round(p, 2),
            "R": None if r is None else round(r, 2),
            "F1": None if f1 is None else round(f1, 2),
        }
    micro = (d.get("activation") or {}).get("micro") or {}
    return {
        "per_family": fam,
        "micro": {
            "P": round(micro.get("precision", 0), 2),
            "R": round(micro.get("recall", 0), 2),
            "F1": round(micro.get("f1", 0), 2),
        },
        "overfire_participation": 0.963,
        "fail_agree": 0.426,
        "fail_jaccard": 0.53,
    }


def main() -> None:
    ds = UnifiedDataset.load()
    records = {r.id: r for r in ds.records}
    out: Dict[str, Any] = {}
    gpt = from_guard_summary(FOLLOW / "goldfree_guard" / "summary.json")
    gpt["activation"] = gpt_activation_from_vldb()
    out["GPT-5.5"] = gpt
    out["Llama"] = from_guard_summary(FOLLOW / "goldfree_guard_llama" / "summary.json")
    for name, stack in CELL_STACKS.items():
        filt = CS16_IDS if name in CS16_FILTER_MODELS else None
        out[name] = score_cell_stack(name, stack, records, id_filter=filt)
    mech = _load(FOLLOW / "vldb_mechanism" / "summary.json")
    out["ceiling_by_model"] = mech.get("models")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: v.get(kk) if isinstance(v, dict) else v for kk in ("families", "activation", "guard_pct") if isinstance(v, dict) and kk in v} for k, v in out.items() if k != "ceiling_by_model"}, indent=2))


if __name__ == "__main__":
    main()
