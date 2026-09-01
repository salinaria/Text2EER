#!/usr/bin/env python3
"""
Run all eval methods with each cheap/strong OpenRouter judge model.

Resumes: skips models that already have a complete summary.json for the same
record set unless --force is passed.

Usage::
    python3 run_judge_model_evals.py
    python3 run_judge_model_evals.py --force
    python3 run_judge_model_evals.py --models inclusionai/ling-2.6-flash
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.declarative_procedural import run_declarative_probes
from eer.eval_methods.suite import (
    DEFAULT_METHODS,
    EvalContext,
    aggregate_method_reports,
    run_all_methods,
)
from eer.openrouter_models import EVAL_JUDGE_MODELS
from eer.splits import filter_by_split, load_splits

load_dotenv()
os.environ.setdefault("LLM_BACKEND", "openrouter")

RESEARCH = Path(__file__).resolve().parents[1]
EXP_DIR = RESEARCH / "Experiments" / "text-to-eerd" / "test"
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods"


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "-")


def _load_records():
    have_pred = {p.parent.name for p in EXP_DIR.glob("*/pipeline.json")}
    dataset = UnifiedDataset.load()
    splits = load_splits()
    records = [r for r in filter_by_split(dataset, "test", splits) if r.id in have_pred]
    if not records:
        records = [r for r in dataset.records if r.id in have_pred]
    return records, have_pred


def _highlight_means(summary: dict) -> dict:
    means = {}
    for mname, block in summary.get("methods", {}).items():
        m = block.get("means", {})
        for k, v in m.items():
            if mname == "llm_judge" or k in (
                "cycle_score",
                "core_triple_recall",
                "coverage",
                "quantity_score",
                "execution_score",
                "combined_mean",
                "query_support_rate",
                "utility",
                "procedural.procedural_accuracy",
                "node_f1",
                "ambiguity_score",
            ):
                means[f"{mname}.{k}"] = v
    return means


def run_one_model(model: str, records, force: bool = False) -> dict:
    slug = _slug(model)
    out_dir = OUT_ROOT / slug / "test"
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("n_records") == len(records):
            print(f"[SKIP] {model} already complete ({len(records)} records)")
            return {
                "declarative_accuracy": existing.get("declarative_probes", {}).get(
                    "declarative_accuracy"
                ),
                "means": _highlight_means(existing),
                "out_dir": str(out_dir),
                "skipped": True,
            }

    print(f"\n===== JUDGE MODEL: {model} =====", flush=True)
    decl = run_declarative_probes(use_llm=True, model=model)
    print(
        f"  declarative_accuracy={decl.get('declarative_accuracy')} "
        f"backend={decl.get('backend')}",
        flush=True,
    )

    results = []
    for i, rec in enumerate(records, 1):
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        pipe_path = EXP_DIR / rec.id / "pipeline.json"
        with open(pipe_path, encoding="utf-8") as f:
            predicted = from_dict(json.load(f)["canonical"])
        print(f"  [{i}/{len(records)}] {rec.id} ...", flush=True)
        ctx = EvalContext(
            gold=gold,
            text=text,
            predicted=predicted,
            reconstructions=[predicted],
            use_llm=True,
            use_nli=False,
            model=model,
            declarative_cache=decl,
        )
        results.append(
            {
                "id": rec.id,
                "source": rec.source,
                "text_tier": getattr(rec, "text_tier", ""),
                "text_length": len(text),
                "judge_model": model,
                "methods": run_all_methods(ctx, methods=DEFAULT_METHODS),
            }
        )

    summary = aggregate_method_reports(results)
    summary["judge_model"] = model
    summary["declarative_probes"] = {
        "declarative_accuracy": decl.get("declarative_accuracy"),
        "backend": decl.get("backend"),
        "probes": [
            {"id": p["id"], "correct": p.get("correct")} for p in decl.get("probes", [])
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_record.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"  → {out_dir}", flush=True)
    return {
        "declarative_accuracy": decl.get("declarative_accuracy"),
        "means": _highlight_means(summary),
        "out_dir": str(out_dir),
        "skipped": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-run even if complete")
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated OpenRouter model IDs (default: EVAL_JUDGE_MODELS)",
    )
    args = parser.parse_args()

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(EVAL_JUDGE_MODELS)
    )
    records, have_pred = _load_records()
    print(f"[*] pipeline folders: {len(have_pred)} | matched records: {len(records)}")
    print(f"[*] models: {models}")

    comparison = {
        "models": {},
        "n_records": len(records),
        "judge_pool": models,
        "record_ids": [r.id for r in records],
    }
    for model in models:
        comparison["models"][model] = run_one_model(model, records, force=args.force)

    cmp_path = OUT_ROOT / "judge_model_comparison.json"
    with open(cmp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("\n========== COMPARISON ==========")
    for model, block in comparison["models"].items():
        print(f"\n{model}  (skipped={block.get('skipped')})")
        print(f"  declarative={block.get('declarative_accuracy')}")
        for k in sorted(block.get("means", {})):
            if (
                k.startswith("llm_judge.")
                or k.endswith("combined_mean")
                or k.endswith("cycle_score")
                or k.endswith("execution_score")
                or "procedural" in k
            ):
                print(f"  {k}={block['means'][k]}")
    print(f"\n[*] Wrote {cmp_path}")


if __name__ == "__main__":
    main()
