#!/usr/bin/env python3
"""
Self-audit ablation (efficient): reuse cached FEV-with-audit from the headline
stack; only re-run inventory→EER→refine with audit disabled.

Usage::
    cd Research/Codes
    OPENROUTER_PIN_MODEL=1 python3 -u run_self_audit_ablation.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.fact_preserving_pipeline import procedural_refine, run_arm_fact_direct
from eer.facts import extract_facts
from eer.semantic_match import match_facts_semantic
from eer.usage_meter import aggregate_usage_rows, pop_meter, reset_meter

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"
os.environ.setdefault("OPENROUTER_PIN_MODEL", "1")

RESEARCH = Path(__file__).resolve().parents[1]
STACK = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
)
OUT_ROOT = (
    RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "self_audit_ablation"
)


def soft_scores(gold, pred_graph) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred_graph)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    f1 = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    return {"soft_fact_f1": f1}


def score_all(gold, pred_graph) -> Dict[str, float]:
    dec = score_decomposed(pred_graph, gold)
    proc = score_procedural_application(pred_graph, gold)
    out = {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }
    out.update(soft_scores(gold, pred_graph))
    return out


def apply_gold_guard(
    draft_scores: Dict[str, float], refined_scores: Dict[str, float]
) -> Tuple[Dict[str, float], bool, str]:
    nd = refined_scores["node_f1"] - draft_scores["node_f1"]
    ed = refined_scores["edge_f1"] - draft_scores["edge_f1"]
    if nd < 0 or ed < 0:
        return draft_scores, False, f"reject (Δnode={nd:+.3f}, Δedge={ed:+.3f})"
    return refined_scores, True, f"accept (Δnode={nd:+.3f}, Δedge={ed:+.3f})"


def _resolve_text(rec) -> str:
    for v in ("human", "source", "technical"):
        try:
            t = rec.load_text(variant=v) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    return ""


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="fev_audit_ablation_cs54")
    args = ap.parse_args()

    stack_cells = json.loads((STACK / "per_cell.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in stack_cells if r.get("ok")]
    if args.limit and args.limit > 0:
        ids = ids[: args.limit]
    cached = {r["id"]: r for r in stack_cells if r.get("ok")}

    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    out = OUT_ROOT / f"{args.tag}_{args.model.replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {r["id"] for r in per_cell if r.get("ok")}

    print(
        f"[audit-ablation] n={len(ids)} model={args.model} "
        f"(reuse cached FEV+audit; run no-audit only)",
        flush=True,
    )
    for i, rid in enumerate(ids, 1):
        if rid in done and not args.force:
            print(f"  [{i}/{len(ids)}] {rid} SKIP", flush=True)
            continue
        rec = by_id[rid]
        gold = rec.to_graph()
        text = _resolve_text(rec)
        print(f"  [{i}/{len(ids)}] {rid} ...", flush=True)
        row: Dict[str, Any] = {"id": rid, "ok": False, "model": args.model}
        try:
            c = cached[rid]
            with_audit = (c.get("scores") or {}).get("F_Q2")
            a_scores = (c.get("scores") or {}).get("A")
            guard_meta = (c.get("refine_meta") or {}).get("F_Q2") or {}

            reset_meter()
            t0 = time.time()
            no_audit = run_arm_fact_direct(text, model=args.model, audit=False)
            f0_scores = score_all(gold, no_audit.predicted_graph)
            pipe0, meta0 = procedural_refine(
                text, no_audit.predicted_json, gold, model=args.model
            )
            raw0 = score_all(gold, pipe0.graph)
            guarded0, acc0, why0 = apply_gold_guard(f0_scores, raw0)
            usage_without = pop_meter()

            row.update(
                {
                    "ok": True,
                    "scores": {
                        "A": a_scores,
                        "FEV_with_audit": with_audit,
                        "FEV_no_audit": guarded0,
                        "FEV_no_audit_raw": raw0,
                        "F_no_audit": f0_scores,
                    },
                    "guard": {
                        "with_audit": {
                            "accepted": guard_meta.get("guard_accepted"),
                            "reason": guard_meta.get("guard_reason"),
                        },
                        "no_audit": {"accepted": acc0, "reason": why0},
                    },
                    "usage": {"no_audit": usage_without},
                    "elapsed_s": round(time.time() - t0, 1),
                    "reused_with_audit_from_stack": True,
                }
            )
            print(
                f"    with(cached): n={with_audit['node_f1']:.3f} p={with_audit['procedural']:.3f} | "
                f"no: n={guarded0['node_f1']:.3f} p={guarded0['procedural']:.3f} "
                f"{row['elapsed_s']}s",
                flush=True,
            )
        except Exception as exc:
            try:
                pop_meter()
            except Exception:
                pass
            row["error"] = str(exc)[:500]
            print(f"    FAIL {exc}", flush=True)

        per_cell = [r for r in per_cell if r.get("id") != rid]
        per_cell.append(row)
        cells_path.write_text(json.dumps(per_cell, indent=2), encoding="utf-8")
        (out / "cells").mkdir(exist_ok=True)
        (out / "cells" / f"{rid}.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )

    metrics = ["node_f1", "edge_f1", "procedural", "soft_fact_f1"]
    arms = ["A", "FEV_with_audit", "FEV_no_audit"]
    means = {}
    for a in arms:
        rows = [
            r["scores"][a]
            for r in per_cell
            if r.get("ok") and (r.get("scores") or {}).get(a)
        ]
        # soft may be missing on cached A/F_Q2
        means[a] = mean_of(rows, [k for k in metrics if any(k in r for r in rows)])

    summary = {
        "model": args.model,
        "n_ok": sum(1 for r in per_cell if r.get("ok")),
        "means": means,
        "delta_no_minus_with": {
            k: round(
                means.get("FEV_no_audit", {}).get(k, 0)
                - means.get("FEV_with_audit", {}).get(k, 0),
                4,
            )
            for k in ("node_f1", "edge_f1", "procedural")
        },
        "usage_without": aggregate_usage_rows(
            [
                r["usage"]["no_audit"]
                for r in per_cell
                if r.get("ok") and (r.get("usage") or {}).get("no_audit")
            ]
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Self-audit ablation (FEV ± Stage-1 audit)",
        "",
        f"n_ok={summary['n_ok']} model=`{args.model}`",
        "With-audit = cached headline FEV (stack). No-audit = fresh inventory without audit + guarded refine.",
        "",
        "| Arm | Node | Edge | Proc |",
        "|-----|-----:|-----:|-----:|",
    ]
    for a in arms:
        m = means.get(a) or {}
        lines.append(
            f"| {a} | {m.get('node_f1',0):.3f} | {m.get('edge_f1',0):.3f} | "
            f"{m.get('procedural',0):.3f} |"
        )
    d = summary["delta_no_minus_with"]
    lines += [
        "",
        f"Δ (no-audit − with-audit): node={d['node_f1']:+.3f} edge={d['edge_f1']:+.3f} "
        f"proc={d['procedural']:+.3f}",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
