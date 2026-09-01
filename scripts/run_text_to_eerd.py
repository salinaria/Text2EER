#!/usr/bin/env python3
"""
Text-to-EERD experiment runner.

Runs the full designed pipeline on the unified dataset:
  1. Stage 1: recall-optimized LLM extractor
  2. Stage 2: deterministic canonicalizer + validator
  3. Baseline: vanilla one-shot LLM (no validator)
  4. Ablation: pipeline without validator stage
  5. Render: Chen + Crow's Foot diagrams from canonical IR

Usage::

    # Local Ollama + Llama 4 (default on this machine)
    python3 run_text_to_eerd.py --split test --limit 10

    # Or explicitly:
    LLM_BACKEND=ollama OLLAMA_MODEL=llama4:scout python3 run_text_to_eerd.py --split test

    # Cloud fallback (key lives in Research/Codes/.env, never on the command line):
    LLM_BACKEND=openrouter python3 run_text_to_eerd.py

    python3 run_text_to_eerd.py --split test --mock   # gold-as-prediction sanity check
    python3 run_text_to_eerd.py --train-discriminator
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.baseline import BaselineResult, run_baseline, save_baseline_output
from eer.discriminator import HumanStyleDiscriminator
from eer.extractor import extract_from_text, save_extractor_output
from eer.pipeline import canonicalize_and_validate, run_full_pipeline
from eer.render import render_to_file
from eer.splits import build_splits, filter_by_split, load_splits, save_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "Experiments" / "text-to-eerd"


def train_discriminator(dataset: UnifiedDataset) -> HumanStyleDiscriminator:
    """Train human-style discriminator on human vs benchmark graphs."""
    canon = dataset.fit_canonicalizer()
    human = [r.to_graph() for r in dataset.filter("books") + dataset.filter("internet")]
    generated = [r.to_graph() for r in dataset.filter("benchmark")]
    disc = HumanStyleDiscriminator().fit(human, generated, canonicalizer=canon)

    out_dir = PROJECT_ROOT / "Dataset" / "unified"
    disc.save(out_dir / "discriminator.pkl")
    disc.save_report_json(out_dir / "discriminator_report.json")
    print(f"[*] Discriminator trained — CV accuracy: {disc.training_accuracy}")
    return disc


def _record_ready(rec) -> bool:
    """True if record has gold schema + NL text (v3 slim index compatible)."""
    has_gold = bool(rec.ground_truth) or (
        rec.ground_truth_path and rec._resolve_schema_path() and rec._resolve_schema_path().exists()
    )
    has_text = bool(rec.generated_text or rec.instruction or rec.load_text())
    return has_gold and has_text


def process_record(
    record,
    canonicalizer,
    model: str,
    output_dir: Path,
    mock: bool = False,
    render: bool = True,
) -> dict:
    """Run pipeline + baseline on one dataset record."""
    text = record.generated_text or record.instruction or record.load_text() or ""
    gold = record.to_graph()
    rec_dir = output_dir / record.id
    rec_dir.mkdir(parents=True, exist_ok=True)

    summary = {"id": record.id, "source": record.source}

    if mock:
        import json as _json
        with open(record.ground_truth_path, encoding="utf-8") as f:
            raw = _json.load(f)
        from eer.extractor import ExtractorResult
        from eer.pipeline import FullPipelineResult

        ext = ExtractorResult(raw_json=raw, model="mock", source_text=text)
        pipe = canonicalize_and_validate(raw, canonicalizer=canonicalizer, source_text=text)
        full = FullPipelineResult(extractor=ext, pipeline=pipe)
        baseline_raw = raw
        save_baseline_output(
            BaselineResult(raw_json=raw, model="mock", source_text=text),
            str(rec_dir / "baseline.json"),
        )
    else:
        full = run_full_pipeline(text, canonicalizer=canonicalizer, model=model)
        baseline = run_baseline(text, model=model)
        save_baseline_output(baseline, str(rec_dir / "baseline.json"))
        save_extractor_output(full.extractor, str(rec_dir / "extractor_raw.json"))
        baseline_raw = baseline.raw_json

    # Save pipeline outputs
    with open(rec_dir / "pipeline.json", "w", encoding="utf-8") as f:
        json.dump(full.to_dict(), f, indent=2, ensure_ascii=False)

    # Baseline through validator for fair comparison
    baseline_pipe = canonicalize_and_validate(
        baseline_raw, canonicalizer=canonicalizer, source_text=text
    )
    with open(rec_dir / "baseline_validated.json", "w", encoding="utf-8") as f:
        json.dump(baseline_pipe.to_dict(), f, indent=2, ensure_ascii=False)

    if render:
        try:
            render_to_file(full.pipeline.graph, str(rec_dir / "chen"), notation="chen", title=record.id)
            render_to_file(full.pipeline.graph, str(rec_dir / "crows"), notation="crows", title=record.id)
        except Exception as exc:
            summary["render_error"] = str(exc)

    summary["validation_valid"] = full.pipeline.validation.valid
    summary["unresolved_count"] = len(full.pipeline.validation.unresolved)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-to-EERD experiment runner")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0, help="Max records (0 = all)")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "llama4:16x17b"))
    parser.add_argument("--mock", action="store_true", help="Use gold JSON as extractor output")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--train-discriminator", action="store_true")
    parser.add_argument("--rebuild-dataset", action="store_true")
    args = parser.parse_args()

    if args.rebuild_dataset:
        from build_unified_dataset import main as build_main
        build_main()

    print("[*] Loading unified dataset...")
    dataset = UnifiedDataset.load()

    splits_path = PROJECT_ROOT / "Dataset" / "unified" / "splits.json"
    if not splits_path.exists():
        splits = build_splits(dataset)
        save_splits(splits)
        print(f"[*] Built splits → {splits_path}")
    else:
        splits = load_splits()

    disc = train_discriminator(dataset) if args.train_discriminator else None

    records = filter_by_split(dataset, args.split, splits)
    records = [r for r in records if _record_ready(r)]
    if args.limit:
        records = records[: args.limit]

    print(f"[*] Processing {len(records)} records from split={args.split} (mock={args.mock})")
    if not args.mock:
        from eer.llm_client import get_backend, get_api_key, ollama_available, ollama_has_model
        from eer.openrouter_models import get_model_for_task
        backend = get_backend()
        if not args.model or args.model == os.environ.get("OLLAMA_MODEL", "llama4:16x17b"):
            args.model = get_model_for_task("extractor")
        print(f"[*] LLM backend: {backend}, model: {args.model}")
        if backend == "openrouter":
            get_api_key()
        elif backend == "ollama":
            if not ollama_available():
                print("[ERROR] Ollama is not running. Start it with: ollama serve")
                sys.exit(1)
            if not ollama_has_model(args.model):
                print(f"[ERROR] Model '{args.model}' not found in Ollama.")
                print(f"        Pull it with: ollama pull {args.model}")
                sys.exit(1)

    canonicalizer = dataset.fit_canonicalizer()
    model_slug = args.model.replace("/", "_").replace(":", "-")
    output_dir = OUTPUT_ROOT / model_slug / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for i, rec in enumerate(records, 1):
        print(f"  [{i}/{len(records)}] {rec.id}")
        try:
            s = process_record(
                rec,
                canonicalizer,
                args.model,
                output_dir,
                mock=args.mock,
                render=not args.no_render,
            )
            summaries.append(s)
        except Exception as exc:
            print(f"  [FAIL] {rec.id}: {exc}")
            summaries.append({"id": rec.id, "error": str(exc)})

    report_path = output_dir / "run_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "count": len(summaries), "records": summaries}, f, indent=2)
    print(f"\n[*] Done — summary → {report_path}")


if __name__ == "__main__":
    main()
