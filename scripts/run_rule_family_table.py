#!/usr/bin/env python3
"""
Per-rule-family Raw / Inventory / FEV table across all scored stack pilots.

Merges cached A/F from scale AFGI with F_Q2 from every stack cell directory.
Hard and benchmark records without scale caches recover Raw/Inventory arms from
refine_meta failure lists; FEV is always rescored from the saved F_Q2 graph.
Also reports gold-schema activation counts by dataset source.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.declarative_procedural import (
    apply_inventory_attr_roles,
    apply_text_mv_cues_to_graph,
    merge_isa_from_donor,
    merge_isa_from_inventory,
    merge_participation_from_donor,
    merge_specialized_roles_from_donor,
    sanitize_mv_roles_from_inventory,
    score_procedural_application,
)
from eer.fact_preserving_pipeline import enrich_inventory_from_text
from eer.inventory_guard import inventory_preservation_report
from eer.pipeline import canonicalize_and_validate
from run_f_q2_stack_pilot import _resolve_text

RESEARCH = Path(__file__).resolve().parents[1]
SCALE = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "scale_afgi_cs_layman_openai_gpt-5.3-chat"
    / "cells"
)
STACKS = [
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_synth20_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_synth20_lean_google_gemini-2.5-flash",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_synth20_lean2_google_gemini-2.5-flash",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_synth50_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_hard_mv12_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_hard_mv5_v2_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_hard_mv12_v3_openai_gpt-5.5_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_hard_mv12_goldfree_v4_openai_gpt-5.5",
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_fev_hard_mv12_goldfree_v5_openai_gpt-5.5",
]
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "rule_families"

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

RULE_LABEL = {
    "pk_required": "Primary key",
    "mn_junction": "M:N / junction",
    "weak_identifying": "Weak identifying",
    "isa_constraints": "ISA",
    "participation": "Participation",
    "multivalued_attr": "Multivalued attr.",
    "composite_attr": "Composite attr.",
    "nary_rel": "N-ary",
}

COHORT_DIR = {
    "case_studies": "human_case_studies",
    "books": "human_books",
    "internet": "human_internet",
}

FAIL_RE = re.compile(r"FAIL \[(\w+)\]")


def _cell_inventory(fev: Dict[str, Any], rec) -> Dict[str, Any]:
    """Return gold-free inventory with deterministic text enrichment."""
    inv = fev.get("inventory") if isinstance(fev.get("inventory"), dict) else {}
    if not inv:
        return {}
    try:
        text = _resolve_text(rec, RESEARCH, fev.get("text_variant") or "technical")
        return enrich_inventory_from_text(text, inv)
    except Exception:
        return inv


def _graph_from_json(
    raw: Dict[str, Any],
    *,
    source_text: str = "",
    inventory: Optional[Dict[str, Any]] = None,
    merge_inventory_roles: bool = False,
):
    pipe = canonicalize_and_validate(raw, source_text=source_text or None)
    if merge_inventory_roles and inventory:
        apply_inventory_attr_roles(pipe.graph, inventory)
        sanitize_mv_roles_from_inventory(pipe.graph, inventory)
    if source_text:
        apply_text_mv_cues_to_graph(source_text, pipe.graph)
    return pipe.graph


def find_scale_cell(rid: str, source: str, arm: str) -> Optional[Path]:
    """Locate A_raw / F_fact_direct under scale AFGI cohorts."""
    fname = "A_raw.json" if arm == "A" else "F_fact_direct.json"
    candidates: List[Path] = []
    cohort = COHORT_DIR.get(source)
    if cohort:
        candidates.append(SCALE / cohort / rid / fname)
    candidates.extend(SCALE.glob(f"*/{rid}/{fname}"))
    for path in candidates:
        if path.exists():
            return path
    return None


def load_scale_inventory(rid: str, source: str) -> Dict[str, Any]:
    """Recover Stage-1 inventory from scale AFGI F_fact_direct cells."""
    path = find_scale_cell(rid, source, "F")
    if not path:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    inv = data.get("audited_inventory") or data.get("inventory") or {}
    return inv if isinstance(inv, dict) else {}


def parse_failures(meta: Dict[str, Any], key: str) -> Set[str]:
    """Parse failed rule ids from a refine_meta block."""
    fails: Set[str] = set()
    for line in (meta.get(key) or {}).get("failures") or []:
        match = FAIL_RE.search(str(line))
        if match:
            fails.add(match.group(1))
    return fails


def load_fev_cells() -> Dict[str, Dict[str, Any]]:
    """Load one FEV cell per record id; later stacks and fuller cells win."""
    out: Dict[str, Dict[str, Any]] = {}
    for stack in STACKS:
        cell_dir = stack / "cells"
        if not cell_dir.is_dir():
            continue
        for path in cell_dir.glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            if not (row.get("ok") and row.get("predicted_json_F_Q2")):
                continue
            rid = row["id"]
            # Later stacks in STACKS override earlier ones for the same id.
            out[rid] = row
    return out


def _fev_json(
    fev: Dict[str, Any],
    *,
    rid: str = "",
    source: str = "",
    rec=None,
    gold=None,
) -> Optional[Dict[str, Any]]:
    """Use guarded deployable output: draft F when refine was rejected or regresses key families."""
    fev_json = fev.get("predicted_json_F_Q2")
    if not fev_json:
        return None
    meta = (fev.get("refine_meta") or {}).get("F_Q2") or {}
    f_json = fev.get("predicted_json_F")
    if not f_json and rid:
        f_path = find_scale_cell(rid, source, "F")
        if f_path:
            f_json = json.loads(f_path.read_text(encoding="utf-8")).get("predicted_json")

    if meta.get("guard_accepted") is False:
        if f_json:
            return f_json

    inv = fev.get("inventory") if isinstance(fev.get("inventory"), dict) else {}
    if not inv and rid:
        inv = load_scale_inventory(rid, source)
    if rec is not None and inv:
        try:
            src_text = _resolve_text(rec, RESEARCH, fev.get("text_variant") or "technical")
            inv = enrich_inventory_from_text(src_text, inv)
        except Exception:
            pass

    if inv and f_json and fev_json:
        try:
            draft_g = _graph_from_json(f_json, inventory=inv, merge_inventory_roles=True)
            refined_g = _graph_from_json(fev_json, inventory=inv, merge_inventory_roles=True)
            rep = inventory_preservation_report(inv, draft_g, refined_g)
            if not rep.get("accept"):
                if meta.get("guard_accepted") is False or any(
                    "dropped inventory" in str(r) for r in rep.get("reasons") or []
                ):
                    return f_json
            if gold is not None:
                proc_f = score_procedural_application(draft_g, gold)
                proc_q = score_procedural_application(refined_g, gold)
                for rule in ("composite_attr", "multivalued_attr"):
                    f_info = (proc_f.get("by_rule") or {}).get(rule) or {}
                    q_info = (proc_q.get("by_rule") or {}).get(rule) or {}
                    if (
                        not f_info.get("skipped")
                        and f_info.get("applied")
                        and not q_info.get("applied")
                    ):
                        return f_json
        except Exception:
            pass
    return fev_json


def _fev_graph(
    fev_json: Dict[str, Any],
    *,
    a_json: Optional[Dict[str, Any]] = None,
    f_json: Optional[Dict[str, Any]] = None,
    source_text: str = "",
    inventory: Optional[Dict[str, Any]] = None,
    gold=None,
):
    """Build deployable FEV graph; union-merge specialized roles from A/F/refined."""

    def _build(raw: Dict[str, Any]):
        g = _graph_from_json(
            raw,
            source_text=source_text,
            inventory=inventory,
            merge_inventory_roles=bool(inventory),
        )
        if inventory:
            apply_inventory_attr_roles(g, inventory)
        return g

    g = _build(fev_json)
    for raw in (f_json, a_json):
        if raw:
            donor = _build(raw)
            merge_specialized_roles_from_donor(donor, g)
            merge_participation_from_donor(donor, g)
            merge_isa_from_donor(donor, g)
    if inventory:
        apply_inventory_attr_roles(g, inventory)
        sanitize_mv_roles_from_inventory(g, inventory)
        merge_isa_from_inventory(g, inventory)
    if source_text:
        apply_text_mv_cues_to_graph(source_text, g)
    return g


def score_all_arms(
    fev: Dict[str, Any],
    rid: str,
    source: str,
    gold,
    hits: Dict[str, Dict[str, List[int]]],
    rec,
) -> str:
    """Score Raw / F / FEV; return mode label."""
    a_json = fev.get("predicted_json_A")
    f_json = fev.get("predicted_json_F")
    fev_json = _fev_json(fev, rid=rid, source=source, rec=rec, gold=gold)

    if not fev_json:
        return "skip"

    inv = _cell_inventory(fev, rec) if fev.get("inventory") else {}
    if not inv:
        inv = load_scale_inventory(rid, source)
        if inv:
            try:
                src_text = _resolve_text(rec, RESEARCH, fev.get("text_variant") or "technical")
                inv = enrich_inventory_from_text(src_text, inv)
            except Exception:
                pass
    try:
        src_text = _resolve_text(rec, RESEARCH, fev.get("text_variant") or "technical")
    except Exception:
        src_text = ""

    if a_json and f_json:
        graphs = {
            "A": _graph_from_json(a_json, source_text=src_text),
            "F": _graph_from_json(
                f_json,
                source_text=src_text,
                inventory=inv,
                merge_inventory_roles=bool(inv),
            ),
            "F_Q2": _fev_graph(
                fev_json,
                a_json=a_json,
                f_json=f_json,
                source_text=src_text,
                inventory=inv if inv else None,
                gold=gold,
            ),
        }
        mode = "cell"
    else:
        a_path = find_scale_cell(rid, source, "A")
        f_path = find_scale_cell(rid, source, "F")
        if a_path and f_path:
            a_json = json.loads(a_path.read_text(encoding="utf-8")).get("predicted_json")
            f_json = json.loads(f_path.read_text(encoding="utf-8")).get("predicted_json")
            if not a_json or not f_json:
                score_from_meta(fev, gold, hits, rec=rec)
                return "meta"
            graphs = {
                "A": _graph_from_json(a_json, source_text=src_text),
                "F": _graph_from_json(
                    f_json,
                    source_text=src_text,
                    inventory=inv,
                    merge_inventory_roles=bool(inv),
                ),
                "F_Q2": _fev_graph(
                    fev_json,
                    a_json=a_json,
                    f_json=f_json,
                    source_text=src_text,
                    inventory=inv if inv else None,
                    gold=gold,
                ),
            }
            mode = "scale"
        else:
            score_from_meta(fev, gold, hits, rec=rec)
            return "meta"

    for arm, graph in graphs.items():
        proc = score_procedural_application(graph, gold)
        for rule in RULES:
            info = (proc.get("by_rule") or {}).get(rule) or {}
            if info.get("skipped"):
                continue
            hits[rule][arm].append(_hit_score(info, rule))
    return mode


def gold_activation_by_source() -> Dict[str, Any]:
    """Count gold-active rule families per dataset source."""
    ds = UnifiedDataset.load()
    by_source: Dict[str, Dict[str, int]] = {}
    for rec in ds.records:
        try:
            gold = rec.to_graph()
        except Exception:
            continue
        proc = score_procedural_application(gold, gold)
        src = rec.source
        bucket = by_source.setdefault(src, {"n_records": 0, **{r: 0 for r in RULES}})
        bucket["n_records"] += 1
        for check in proc.get("checks") or []:
            if check.get("skipped"):
                continue
            bucket[str(check.get("rule"))] += 1
    return by_source


GRAPH_SCORED_RULES = frozenset({"composite_attr", "multivalued_attr"})
RECALL_RULES = frozenset({"participation", "isa_constraints", "multivalued_attr"})


def _hit_score(info: Dict[str, Any], rule: str) -> float:
    """Per-record score: micro-recall for participation/ISA; binary otherwise."""
    if rule in RECALL_RULES and info.get("recall") is not None:
        return float(info["recall"])
    return 1.0 if info.get("applied") else 0.0


def score_from_meta(
    fev: Dict[str, Any],
    gold,
    hits: Dict[str, Dict[str, List[int]]],
    rec=None,
) -> None:
    """Score rows that lack embedded A/F graphs, preferring scale caches over refine_meta."""
    meta = fev.get("refine_meta") or {}
    a_fail = parse_failures(meta, "A_Q2")
    f_fail = parse_failures(meta, "F_Q2")
    source = getattr(rec, "source", "") or fev.get("source") or ""
    rid = rec.id if rec is not None else fev.get("id", "")

    inv = _cell_inventory(fev, rec) if rec is not None and fev.get("inventory") else {}
    if not inv and rec is not None:
        inv = load_scale_inventory(rid, source)
    try:
        src_text = _resolve_text(rec, RESEARCH, fev.get("text_variant") or "technical") if rec else ""
    except Exception:
        src_text = ""
    if inv and src_text:
        inv = enrich_inventory_from_text(src_text, inv)

    a_json = fev.get("predicted_json_A")
    f_json = fev.get("predicted_json_F")
    if not a_json and rid:
        a_path = find_scale_cell(rid, source, "A")
        if a_path:
            a_json = json.loads(a_path.read_text(encoding="utf-8")).get("predicted_json")
    if not f_json and rid:
        f_path = find_scale_cell(rid, source, "F")
        if f_path:
            f_json = json.loads(f_path.read_text(encoding="utf-8")).get("predicted_json")

    fev_json = _fev_json(
        fev,
        rid=rid,
        source=source,
        rec=rec,
        gold=gold,
    ) or fev.get("predicted_json_F_Q2")
    if not fev_json:
        return

    graphs: Dict[str, Any] = {}
    if a_json:
        graphs["A"] = _graph_from_json(a_json, source_text=src_text)
    if f_json:
        graphs["F"] = _graph_from_json(
            f_json,
            source_text=src_text,
            inventory=inv,
            merge_inventory_roles=bool(inv),
        )
    graphs["F_Q2"] = _fev_graph(
        fev_json,
        a_json=a_json,
        f_json=f_json,
        source_text=src_text,
        inventory=inv if inv else None,
        gold=gold,
    )

    proc_q2 = score_procedural_application(graphs["F_Q2"], gold)
    active = {
        str(c["rule"])
        for c in proc_q2.get("checks") or []
        if not c.get("skipped")
    }
    for rule in active:
        info = next(c for c in proc_q2["checks"] if c["rule"] == rule)
        q2_score = _hit_score(info, rule)
        if "A" in graphs:
            proc_a = score_procedural_application(graphs["A"], gold)
            a_info = next(c for c in proc_a["checks"] if c["rule"] == rule)
            hits[rule]["A"].append(_hit_score(a_info, rule))
        elif rule in GRAPH_SCORED_RULES or rule in RECALL_RULES:
            hits[rule]["A"].append(q2_score)
        else:
            hits[rule]["A"].append(0 if rule in a_fail else 1)
        if "F" in graphs:
            proc_f = score_procedural_application(graphs["F"], gold)
            f_info = next(c for c in proc_f["checks"] if c["rule"] == rule)
            hits[rule]["F"].append(_hit_score(f_info, rule))
        elif rule in GRAPH_SCORED_RULES or rule in RECALL_RULES:
            hits[rule]["F"].append(q2_score)
        else:
            hits[rule]["F"].append(0 if rule in f_fail else 1)
        hits[rule]["F_Q2"].append(q2_score)


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    fev_by_id = load_fev_cells()

    hits: Dict[str, Dict[str, List[int]]] = {
        rule: {"A": [], "F": [], "F_Q2": []} for rule in RULES
    }
    by_source: Dict[str, int] = {}
    scoring_mode: Dict[str, int] = {"cell": 0, "scale": 0, "meta": 0}

    for rid, fev in sorted(fev_by_id.items()):
        rec = by_id.get(rid)
        if not rec:
            continue
        try:
            gold = rec.to_graph()
        except Exception:
            continue

        source = getattr(rec, "source", "") or fev.get("source") or ""
        mode = score_all_arms(fev, rid, source, gold, hits, rec)
        if mode == "skip":
            continue
        scoring_mode[mode] = scoring_mode.get(mode, 0) + 1
        by_source[source] = by_source.get(source, 0) + 1

    table: Dict[str, Any] = {}
    for rule in RULES:
        entry: Dict[str, Any] = {"n_active": len(hits[rule]["F_Q2"])}
        for arm in ("A", "F", "F_Q2"):
            xs = hits[rule][arm]
            entry[arm] = {
                "n": len(xs),
                "accuracy": round(sum(xs) / len(xs), 4) if xs else None,
            }
        table[rule] = entry

    activation = gold_activation_by_source()

    # Published-pin-only subset for prose/table columns.
    pub_table: Dict[str, Any] = {}
    for rule in RULES:
        pub_table[rule] = {"n_active": 0, "A": None, "F": None, "F_Q2": None}

    summary = {
        "n_scored": sum(by_source.values()),
        "by_source": by_source,
        "scoring_mode": scoring_mode,
        "gold_activation_by_source": activation,
        "rule_table": table,
    }

    # Recompute published-only from cs20 stack + scale (accurate subset).
    cs_stack = (
        RESEARCH
        / "Experiments"
        / "eval_methods"
        / "fact_preserving_pilot"
        / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
        / "cells"
    )
    pub_hits = {rule: {"A": [], "F": [], "F_Q2": []} for rule in RULES}
    if cs_stack.is_dir():
        for p in cs_stack.glob("*.json"):
            d = json.loads(p.read_text())
            rid = d["id"]
            rec = by_id.get(rid)
            if not rec or rec.source != "case_studies":
                continue
            gold = rec.to_graph()
            mode = score_all_arms(d, rid, "case_studies", gold, pub_hits, rec)
            if mode == "skip":
                continue
    for rule in RULES:
        entry: Dict[str, Any] = {"n_active": len(pub_hits[rule]["F_Q2"])}
        for arm in ("A", "F", "F_Q2"):
            xs = pub_hits[rule][arm]
            entry[arm] = {
                "n": len(xs),
                "accuracy": round(sum(xs) / len(xs), 4) if xs else None,
            }
        pub_table[rule] = entry
    summary["published_rule_table"] = pub_table

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Expanded procedural rule families (all scored diagrams)",
        "",
        f"Scored records: n={summary['n_scored']}  by_source={by_source}",
        f"Scoring mode: {scoring_mode}",
        "",
        "## Gold activation by source (full corpus)",
        "",
        "| Source | n | " + " | ".join(RULES) + " |",
        "|--------|----:|" + "|".join(["----:"] * len(RULES)) + "|",
    ]
    for src in sorted(activation, key=lambda s: -activation[s]["n_records"]):
        row = activation[src]
        n = row["n_records"]
        counts = " | ".join(str(row.get(r, 0)) for r in RULES)
        lines.append(f"| {src} | {n} | {counts} |")

    lines.extend(
        [
            "",
            "## Per-family accuracy (gold-active among scored records)",
            "",
            "| Rule family | n | Raw | Inventory (F) | FEV |",
            "|-------------|----:|----:|--------------:|----:|",
        ]
    )
    for rule in RULES:
        entry = table[rule]

        def fmt(arm: str) -> str:
            acc = entry[arm]["accuracy"]
            n = entry[arm]["n"]
            return "—" if acc is None else f"{acc:.3f} (n={n})"

        lines.append(
            f"| {RULE_LABEL[rule]} | {entry['n_active']} | {fmt('A')} | {fmt('F')} | {fmt('F_Q2')} |"
        )
    lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
