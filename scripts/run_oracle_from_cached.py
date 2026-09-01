#!/usr/bin/env python3
"""
Gold-activated verify-then-refine on Direct drafts (oracle ceiling).

Loads cached Arm-A graphs when present; otherwise extracts Direct, writes
``predicted_json_A`` back into the stack cell, then refines with gold-activated
failures (no inventory gate). Gold never enters the refine prompt.

Usage (on Exxact, after a private Ollama is up)::

    LLM_BACKEND=ollama OLLAMA_HOST=http://127.0.0.1:11450 \\
      python3 -u run_oracle_from_cached.py --model qwen3.5:35b --tag qwen
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.fact_preserving_pipeline import procedural_refine, run_arm_raw
from eer.pipeline import canonicalize_and_validate

load_dotenv()

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "oracle_q2"

STACK_PREFIX = {
    "qwen": "stack_f_q2_goldfree_ollama_qwen3.5_35b",
    "llama": "stack_f_q2_goldfree_ollama_llama3.1_8b",
    "gemma": "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
}


def resolve_stack_dir(prefix: str) -> Optional[Path]:
    """Find a stack directory, including Exxact ``{prefix}_{model}`` names."""
    exact = PILOT / prefix
    if (exact / "per_cell.json").exists() or (exact / "cells").is_dir():
        return exact
    matches = sorted(p for p in PILOT.glob(prefix + "*") if p.is_dir())
    return matches[0] if matches else None


def resolve_text(rec, variant: str = "human") -> str:
    """Load published narrative text with filesystem fallbacks."""
    try:
        text = rec.load_text(variant=variant) or ""
    except Exception:
        text = ""
    if text.strip():
        return text
    rid = rec.id
    src = getattr(rec, "source", "") or "case_studies"
    for channel in (variant, "human", "source", "technical"):
        for sub in (src, "case_studies"):
            p = RESEARCH / "Dataset" / "texts" / channel / sub / f"{rid}.txt"
            if p.exists():
                t = p.read_text(encoding="utf-8")
                if t.strip():
                    return t
    return ""


def score_all(gold, pred_graph) -> Dict[str, float]:
    """Node/edge F1 plus gold-activated EER-RC."""
    dec = score_decomposed(gold, pred_graph)
    proc = score_procedural_application(pred_graph, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    """Average selected numeric keys; skip missing values."""
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r and r[k] is not None]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def load_cell(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def published_records(limit: int) -> List[Any]:
    ds = UnifiedDataset.load()
    recs = [r for r in ds.with_gold() if r.source == "case_studies"]
    recs.sort(key=lambda r: r.id)
    return recs[:limit] if limit else recs


def ensure_direct_json(cell: Dict[str, Any], text: str, model: str) -> Dict[str, Any]:
    """Return Direct draft JSON, extracting and caching it when missing."""
    a_json = cell.get("predicted_json_A")
    if isinstance(a_json, dict) and a_json:
        return a_json
    extracted = run_arm_raw(text, model=model)
    return extracted.predicted_json or {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Ollama model tag")
    ap.add_argument("--tag", default="", help="qwen / llama / gemma (stack lookup)")
    ap.add_argument("--stack-dir", default="", help="Override stack directory")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = args.tag or args.model.split(":")[0].split("/")[0]
    prefix = STACK_PREFIX.get(tag, "")
    stack = Path(args.stack_dir) if args.stack_dir else (
        resolve_stack_dir(prefix) if prefix else None
    )
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {r["id"] for r in per_cell if r.get("ok")}

    recs = published_records(args.limit)
    print(
        f"[oracle] tag={tag} model={args.model} n={len(recs)} "
        f"cached={len(done)} stack={stack} host={os.environ.get('OLLAMA_HOST')}",
        flush=True,
    )

    keys = ["node_f1", "edge_f1", "procedural"]
    for i, rec in enumerate(recs, 1):
        if rec.id in done and not args.force:
            print(f"  [{i}/{len(recs)}] {rec.id} SKIP", flush=True)
            continue
        text = resolve_text(rec)
        gold = rec.to_graph()
        if not text.strip() or not gold.entities:
            per_cell.append({"id": rec.id, "ok": False, "error": "missing text/gold"})
            dump_json(cells_path, per_cell)
            continue

        print(f"  [{i}/{len(recs)}] {rec.id} ...", flush=True)
        t0 = time.time()
        src_cell = {}
        if stack is not None:
            src_cell = load_cell(stack / "cells" / f"{rec.id}.json")
        try:
            a_json = ensure_direct_json(src_cell, text, args.model)
            a_graph = canonicalize_and_validate(a_json, source_text=text).graph
            a_scores = score_all(gold, a_graph)
            # Persist Direct graph so query-coverage can fill the D column.
            if stack is not None and a_json and not src_cell.get("predicted_json_A"):
                src_cell["predicted_json_A"] = a_json
                dump_json(stack / "cells" / f"{rec.id}.json", src_cell)

            pipe, meta = procedural_refine(
                text, a_json, gold, model=args.model, inventory=None
            )
            oracle_scores = score_all(gold, pipe.graph)
            row = {
                "id": rec.id,
                "ok": True,
                "model": args.model,
                "activation": "gold",
                "direct": a_scores,
                "oracle_refine": oracle_scores,
                "refine_meta": {
                    "n_failures": meta.get("n_failures"),
                    "skipped_refine": meta.get("skipped_refine"),
                    "failure_activation": meta.get("failure_activation"),
                    "failures": (meta.get("failures") or [])[:12],
                },
                "elapsed_s": round(time.time() - t0, 1),
                "predicted_json_A": a_json,
                "predicted_json_oracle": pipe.canonical_json,
            }
            print(
                f"    D rc={a_scores['procedural']:.3f} -> oracle "
                f"rc={oracle_scores['procedural']:.3f} "
                f"Δ={oracle_scores['procedural'] - a_scores['procedural']:+.3f} "
                f"{row['elapsed_s']}s",
                flush=True,
            )
        except Exception as exc:
            row = {"id": rec.id, "ok": False, "error": str(exc)[:500]}
            print(f"    FAIL {exc}", flush=True)

        per_cell = [r for r in per_cell if r.get("id") != rec.id]
        slim = {
            k: v
            for k, v in row.items()
            if k not in ("predicted_json_A", "predicted_json_oracle")
        }
        per_cell.append(slim)
        dump_json(cells_path, per_cell)
        dump_json(out / "cells" / f"{rec.id}.json", row)

    ok_rows = [r for r in per_cell if r.get("ok")]
    summary = {
        "model": args.model,
        "tag": tag,
        "n_ok": len(ok_rows),
        "n_fail": sum(1 for r in per_cell if not r.get("ok")),
        "direct": mean_of([r["direct"] for r in ok_rows], keys),
        "oracle_refine": mean_of([r["oracle_refine"] for r in ok_rows], keys),
    }
    if ok_rows:
        summary["delta_rc"] = round(
            summary["oracle_refine"]["procedural"] - summary["direct"]["procedural"], 4
        )
    dump_json(out / "summary.json", summary)
    md = [
        f"# Oracle gold-activated refine (`{tag}`)",
        "",
        f"Model: `{args.model}`  n_ok={summary['n_ok']}",
        "",
        "| Arm | n | Node | Edge | RC |",
        "|-----|--:|-----:|-----:|---:|",
        f"| Direct | {summary['direct'].get('n', 0):.0f} | "
        f"{summary['direct'].get('node_f1', 0):.3f} | "
        f"{summary['direct'].get('edge_f1', 0):.3f} | "
        f"{summary['direct'].get('procedural', 0):.3f} |",
        f"| Oracle refine | {summary['oracle_refine'].get('n', 0):.0f} | "
        f"{summary['oracle_refine'].get('node_f1', 0):.3f} | "
        f"{summary['oracle_refine'].get('edge_f1', 0):.3f} | "
        f"{summary['oracle_refine'].get('procedural', 0):.3f} |",
        "",
        f"Δ RC = {summary.get('delta_rc', 0):+.3f}",
        "",
    ]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
