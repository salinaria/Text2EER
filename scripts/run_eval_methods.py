#!/usr/bin/env python3
"""
Run all catalogued Text↔Diagram evaluation methods and compare them.

Usage::

    # Offline (uses existing pipeline predictions + gold + text)
    python3 run_eval_methods.py --split test --limit 10

    # Subset of methods
    python3 run_eval_methods.py --methods execution_match,decoupled_metrics,gricean_quantity

    # With LLM judge / declarative probes
    python3 run_eval_methods.py --use-llm --limit 5

    # Live self-consistency sampling (expensive)
    python3 run_eval_methods.py --live-self-consistency --limit 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.eval_methods.declarative_procedural import run_declarative_probes
from eer.eval_methods.self_consistency import collect_reconstructions_via_extractor
from eer.eval_methods.suite import (
    DEFAULT_METHODS,
    EvalContext,
    METHOD_REGISTRY,
    aggregate_method_reports,
    run_all_methods,
)
from eer.splits import filter_by_split, load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = PROJECT_ROOT / "Experiments" / "text-to-eerd"
OUTPUT_ROOT = PROJECT_ROOT / "Experiments" / "eval_methods"


def _record_ready(rec) -> bool:
    has_gold = bool(rec.ground_truth) or (
        rec.ground_truth_path
        and rec._resolve_schema_path()
        and rec._resolve_schema_path().exists()
    )
    has_text = bool(rec.generated_text or rec.instruction or rec.load_text())
    return bool(has_gold and has_text)


def _load_prediction(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_predicted_graph(rec_dir: Path, gold, mock: bool):
    """Load pipeline canonical graph, or gold when --mock."""
    pipeline_data = _load_prediction(rec_dir / "pipeline.json")
    if pipeline_data and "canonical" in pipeline_data:
        return from_dict(pipeline_data["canonical"]), pipeline_data
    if mock:
        return gold, None
    return None, None


def evaluate_one(
    record,
    experiment_dir: Path,
    methods: List[str],
    mock: bool = False,
    use_llm: bool = False,
    use_nli: bool = True,
    live_self_consistency: bool = False,
    self_consistency_n: int = 3,
    model: Optional[str] = None,
    declarative_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run selected methods on one dataset record."""
    gold = record.to_graph()
    text = record.generated_text or record.instruction or record.load_text() or ""
    rec_dir = experiment_dir / record.id

    predicted, _raw = _load_predicted_graph(rec_dir, gold, mock=mock)
    row: Dict[str, Any] = {
        "id": record.id,
        "source": record.source,
        "text_tier": getattr(record, "text_tier", ""),
        "text_length": len(text),
    }

    if predicted is None:
        row["error"] = "no pipeline output; run run_text_to_eerd.py or pass --mock"
        row["methods"] = {}
        return row

    reconstructions = [predicted]
    # Optional extra saved samples
    for extra in ("pipeline_sample2.json", "pipeline_sample3.json"):
        data = _load_prediction(rec_dir / extra)
        if data and "canonical" in data:
            reconstructions.append(from_dict(data["canonical"]))

    if live_self_consistency and "self_consistency" in methods:
        try:
            live = collect_reconstructions_via_extractor(
                text, n=self_consistency_n, temperature=0.7, model=model
            )
            reconstructions = live
            row["live_self_consistency"] = True
        except Exception as exc:
            row["live_self_consistency_error"] = str(exc)[:200]

    ctx = EvalContext(
        gold=gold,
        text=text,
        predicted=predicted,
        reconstructions=reconstructions,
        use_llm=use_llm,
        use_nli=use_nli,
        model=model,
        declarative_cache=declarative_cache,
    )
    row["methods"] = run_all_methods(ctx, methods=methods)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare all Text↔Diagram evaluation methods"
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true", help="Use gold as prediction")
    parser.add_argument(
        "--tier",
        default="all",
        choices=["human_text", "synthetic_on_real_graph", "benchmark_synthetic", "all"],
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", "llama4:16x17b"),
        help="Experiment folder slug / optional LLM model",
    )
    parser.add_argument(
        "--methods",
        default="",
        help=f"Comma-separated subset. Default=all. Available: {','.join(DEFAULT_METHODS)}",
    )
    parser.add_argument("--use-llm", action="store_true", help="Enable LLM judge/probes")
    parser.add_argument(
        "--no-nli",
        action="store_true",
        help="Disable transformers NLI (span matching only)",
    )
    parser.add_argument(
        "--live-self-consistency",
        action="store_true",
        help="Re-sample extractor N times for ambiguity metric",
    )
    parser.add_argument("--self-consistency-n", type=int, default=3)
    parser.add_argument(
        "--experiment-dir",
        default="",
        help="Override path to per-record pipeline.json folders",
    )
    parser.add_argument("--list-methods", action="store_true")
    args = parser.parse_args()

    if args.list_methods:
        print("Available methods:")
        for name in DEFAULT_METHODS:
            print(f"  - {name}")
        print(f"\nRegistry keys: {', '.join(sorted(METHOD_REGISTRY))}")
        return

    methods = (
        [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.methods
        else list(DEFAULT_METHODS)
    )
    unknown = [m for m in methods if m not in METHOD_REGISTRY]
    if unknown:
        print(f"Unknown methods: {unknown}")
        print(f"Available: {list(METHOD_REGISTRY)}")
        sys.exit(1)

    model_slug = args.model.replace("/", "_").replace(":", "-")
    dataset = UnifiedDataset.load()
    splits = load_splits()
    records = filter_by_split(dataset, args.split, splits)
    if args.tier != "all":
        records = [r for r in records if r.text_tier == args.tier]
    records = [r for r in records if _record_ready(r)]
    if args.limit:
        records = records[: args.limit]

    if args.experiment_dir:
        experiment_dir = Path(args.experiment_dir)
    else:
        candidates = [
            EXPERIMENT_ROOT / model_slug / args.split,
            EXPERIMENT_ROOT / "openai_gpt-oss-20b-free" / args.split,
            EXPERIMENT_ROOT / args.split,
        ]
        experiment_dir = next(
            (p for p in candidates if p.exists()),
            candidates[0],
        )
    print(f"[*] Records: {len(records)} | methods: {methods}")
    print(f"[*] Experiment dir: {experiment_dir}")
    print(f"[*] mock={args.mock} use_llm={args.use_llm} nli={not args.no_nli}")

    declarative_cache = None
    if "declarative_procedural" in methods:
        print("[*] Running declarative probes once (shared across records)...")
        declarative_cache = run_declarative_probes(
            use_llm=args.use_llm, model=args.model if args.use_llm else None
        )

    results: List[Dict[str, Any]] = []
    for i, rec in enumerate(records, 1):
        print(f"  [{i}/{len(records)}] {rec.id}")
        results.append(
            evaluate_one(
                rec,
                experiment_dir,
                methods=methods,
                mock=args.mock,
                use_llm=args.use_llm,
                use_nli=not args.no_nli,
                live_self_consistency=args.live_self_consistency,
                self_consistency_n=args.self_consistency_n,
                model=args.model if args.use_llm or args.live_self_consistency else None,
                declarative_cache=declarative_cache,
            )
        )

    summary = aggregate_method_reports(results)
    summary["split"] = args.split
    summary["tier"] = args.tier
    summary["methods_run"] = methods
    summary["mock"] = args.mock
    if declarative_cache:
        summary["declarative_probes"] = {
            "declarative_accuracy": declarative_cache.get("declarative_accuracy"),
            "backend": declarative_cache.get("backend"),
        }

    out_dir = OUTPUT_ROOT / model_slug / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_record.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Compact comparison table
    print(f"\n{'=' * 72}")
    print("EVAL METHOD COMPARISON (means over records)")
    print(f"{'=' * 72}")
    highlight = {
        "cycle_consistency": "cycle_score",
        "triple_extraction": "core_triple_recall",
        "nli_text_quality": "coverage",
        "gricean_quantity": "quantity_score",
        "execution_match": "execution_score",
        "ged_smatch": "ged_metrics.ged_normalized",
        "decomposed_scoring": "node_f1",
        "whitelist": "whitelist_ratio",
        "decoupled_metrics": "combined_mean",
        "llm_judge": "business_coverage",
        "downstream_queries": "query_support_rate",
        "rate_distortion": "efficiency_f1_per_100tok",
        "self_consistency": "ambiguity_score",
        "declarative_procedural": "procedural.procedural_accuracy",
        "signaling_game": "utility",
    }
    for name in methods:
        block = summary["methods"].get(name, {})
        means = block.get("means", {})
        key = highlight.get(name)
        val = means.get(key) if key else None
        if val is None and means:
            # show first few scalars
            preview = ", ".join(f"{k}={v}" for k, v in list(means.items())[:3])
            print(f"  {name:28s}  {preview}")
        else:
            print(f"  {name:28s}  {key}={val}  (errors={block.get('n_errors', 0)})")

    print(f"\n[*] Results → {out_dir}")


if __name__ == "__main__":
    main()
