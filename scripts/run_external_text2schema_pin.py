#!/usr/bin/env python3
"""
Raw-extract pin on projected external Text2Schema / NL-to-schema packs.

Scores node/edge F1 (and procedure, reported only as a diagnostic) against the
table-as-entity projection. This is **not** a 3NF bake-off and is **not**
merged into the 54-case published FEV headline.

Usage::
    cd Research/Codes
    OPENROUTER_PIN_MODEL=1 python3 -u run_external_text2schema_pin.py \\
        --source menezes --split paper --model openai/gpt-5.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.external_schema_ir import load_jsonl
from eer.fact_preserving_pipeline import procedural_refine, run_arm_fact_direct, run_arm_raw
from eer.inventory_guard import apply_inventory_guard
from eer.ir import from_dict

load_dotenv()
os.environ.setdefault("LLM_BACKEND", "openrouter")
if os.environ.get("LLM_BACKEND", "").lower() != "ollama":
    os.environ.setdefault("OPENROUTER_PIN_MODEL", "1")

RESEARCH = Path(__file__).resolve().parents[1]
PACK_DIR = RESEARCH / "Dataset" / "external" / "converted_ttd_ir"
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "external_text2schema"


def _mean(xs: List[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def _score(pred, gold) -> Dict[str, float]:
    """Node/edge F1 plus gold-activated procedure (diagnostic on projections)."""
    decomp = score_decomposed(pred, gold, apply_whitelist=True)
    proc = score_procedural_application(pred, gold)
    return {
        "node_f1": float(decomp["node_f1"]),
        "edge_f1": float(decomp["edge_f1"]),
        "procedure": float(proc.get("procedural_accuracy") or 0.0),
        "node_precision": float(decomp.get("node_precision") or 0.0),
        "node_recall": float(decomp.get("node_recall") or 0.0),
        "edge_precision": float(decomp.get("edge_precision") or 0.0),
        "edge_recall": float(decomp.get("edge_recall") or 0.0),
    }


def _run_fev_lean(text: str, gold, model: str) -> Dict[str, Any]:
    """Raw extract + inventory draft + inventory-activated refine with guard."""
    raw = run_arm_raw(text, model=model)
    inv_arm = run_arm_fact_direct(text, model=model, audit=False)
    inv = inv_arm.audited_inventory or inv_arm.inventory or {}
    pipe, meta = procedural_refine(
        text, inv_arm.predicted_json, gold, model=model, inventory=inv
    )
    raw_s = _score(raw.predicted_graph, gold)
    inv_s = _score(inv_arm.predicted_graph, gold)
    ref_s = _score(pipe.graph, gold)
    guarded, accepted, why, _rep = apply_inventory_guard(
        inv if isinstance(inv, dict) else {},
        inv_arm.predicted_graph,
        pipe.graph,
        inv_s,
        ref_s,
    )
    fev_s = guarded if accepted else inv_s
    return {
        "raw": raw_s,
        "inventory": inv_s,
        "fev": {
            "node_f1": float(fev_s.get("node_f1") or 0.0),
            "edge_f1": float(fev_s.get("edge_f1") or 0.0),
            "procedure": float(fev_s.get("procedure") or fev_s.get("procedural") or 0.0),
        },
        "guard_accepted": bool(accepted),
        "guard_reason": str(why)[:240],
        "refine_meta": {
            "skipped_refine": meta.get("skipped_refine"),
            "n_failures": meta.get("n_failures"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default="menezes",
        choices=["menezes", "rschema", "scribbledb"],
    )
    ap.add_argument(
        "--split",
        default="paper",
        help="Menezes: paper|new|all. ScribbleDB: imdb|tpch|tpcds|mimiciv|handcrafted|benchmark|all.",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--stem-max",
        type=int,
        default=0,
        help="Menezes: keep numeric stems <= this (20 = SBBD paper range; 12 has no gold).",
    )
    ap.add_argument("--model", default="google/gemini-3.7-flash")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--fev-lean",
        action="store_true",
        help="Run raw + inventory + guarded FEV (3 generator calls), not raw-only.",
    )
    args = ap.parse_args()

    pack_path = PACK_DIR / f"{args.source}.jsonl"
    if not pack_path.is_file():
        raise SystemExit(f"Missing {pack_path}; run convert_external_schemas.py first.")
    rows = load_jsonl(pack_path)
    if args.source == "menezes" and args.split != "all":
        rows = [r for r in rows if r.get("split") == args.split]
    if args.source == "menezes" and args.stem_max:
        kept = []
        for rec in rows:
            stem = str(rec["id"].split(":")[-1])
            try:
                num = int(stem)
            except ValueError:
                continue
            if num <= args.stem_max:
                kept.append(rec)
        rows = kept
    elif args.source == "scribbledb" and args.split == "benchmark":
        rows = [r for r in rows if r.get("corpus") != "handcrafted"]
    elif args.source == "scribbledb" and args.split not in ("", "all"):
        rows = [r for r in rows if r.get("corpus") == args.split]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    tag = "fev" if args.fev_lean else "raw"
    out_dir = OUT_ROOT / f"{args.source}_{args.split}_{tag}_{args.model.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_path = out_dir / "per_cell.json"
    existing: Dict[str, Any] = {}
    if cells_path.is_file():
        existing = json.loads(cells_path.read_text(encoding="utf-8"))

    cells: Dict[str, Any] = dict(existing)
    for i, rec in enumerate(rows, 1):
        rid = rec["id"]
        if rid in cells and cells[rid].get("ok"):
            print(f"[{i}/{len(rows)}] skip {rid}", flush=True)
            continue
        text = (rec.get("text") or "").strip()
        gold = from_dict(rec["gold"])
        t0 = time.time()
        try:
            if args.fev_lean:
                arms = _run_fev_lean(text, gold, args.model)
                cells[rid] = {
                    "ok": True,
                    "source": rec.get("source"),
                    "n_gold_entities": len(gold.entities),
                    **{f"raw_{k}": v for k, v in arms["raw"].items() if k in ("node_f1", "edge_f1", "procedure")},
                    **{f"inv_{k}": v for k, v in arms["inventory"].items() if k in ("node_f1", "edge_f1", "procedure")},
                    "node_f1": arms["fev"]["node_f1"],
                    "edge_f1": arms["fev"]["edge_f1"],
                    "procedure": arms["fev"]["procedure"],
                    "guard_accepted": arms["guard_accepted"],
                    "elapsed_s": round(time.time() - t0, 2),
                }
            else:
                arm = run_arm_raw(text, model=args.model)
                sc = _score(arm.predicted_graph, gold)
                cells[rid] = {
                    "ok": True,
                    "source": rec.get("source"),
                    "n_gold_entities": len(gold.entities),
                    "n_pred_entities": len(arm.predicted_graph.entities),
                    **sc,
                    "elapsed_s": round(time.time() - t0, 2),
                }
            print(
                f"[{i}/{len(rows)}] {rid} node={cells[rid]['node_f1']:.3f} "
                f"edge={cells[rid]['edge_f1']:.3f} proc={cells[rid]['procedure']:.3f}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — pin must survive a bad cell
            cells[rid] = {"ok": False, "error": str(exc)[:400]}
            print(f"[{i}/{len(rows)}] FAIL {rid}: {exc}", flush=True)
        cells_path.write_text(json.dumps(cells, indent=2), encoding="utf-8")

    ok = [c for c in cells.values() if c.get("ok")]
    summary = {
        "source": args.source,
        "split": args.split,
        "model": args.model,
        "fev_lean": bool(args.fev_lean),
        "projection": "tables_as_entities_fks_as_binary_N1",
        "n_attempted": len(rows),
        "n_ok": len(ok),
        "mean_raw_node_f1": _mean([float(c.get("raw_node_f1", c["node_f1"])) for c in ok]),
        "mean_raw_edge_f1": _mean([float(c.get("raw_edge_f1", c["edge_f1"])) for c in ok]),
        "mean_raw_procedure": _mean([float(c.get("raw_procedure", c["procedure"]) or 0) for c in ok]),
        "mean_node_f1": _mean([float(c["node_f1"]) for c in ok]),
        "mean_edge_f1": _mean([float(c["edge_f1"]) for c in ok]),
        "mean_procedure": _mean([float(c["procedure"] or 0) for c in ok]),
        "caveat": (
            "Logical/physical gold projected to TTD IR. Node/edge only; "
            "not a 3NF or table-accuracy bake-off; not merged into TTD n=54."
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
