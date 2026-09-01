#!/usr/bin/env python3
"""Generate NL requirement texts for gold ERD schemas via OpenRouter LLM+RAG."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.llm_text_generator import generate_text_llm
from eer.llm_client import get_backend, get_api_key
from eer.openrouter_models import get_model_for_task, all_task_models
from eer.rag_store import RagStore
from eer.splits import load_splits
from eer.text_layout import text_abspath, text_relpath

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXTS_DIR = PROJECT_ROOT / "Dataset" / "texts"
INDEX_PATH = PROJECT_ROOT / "Dataset" / "index.json"

# Registers tried in order until pool_size reached
REGISTERS = ["project_brief", "textbook_case", "formal_spec", "forum_post", "underspecified", "minimal"]


def _has_llm_text(record_id: str, id_map: dict) -> bool:
    """True if this record already has LLM-generated text (not a placeholder)."""
    entry = id_map.get(record_id, {})
    if entry.get("text_model"):
        tp = text_abspath(PROJECT_ROOT / "Dataset", record_id, "technical")
        return tp.exists() and tp.stat().st_size > 80
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM+RAG text generation (OpenRouter)")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pool-size", type=int, default=1, help="Texts per schema (1 recommended)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--source", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--backend", default=os.environ.get("LLM_BACKEND", "openrouter"))
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="Only schemas with entity+relationship count >= this (hard diagrams)",
    )
    args = parser.parse_args()

    os.environ["LLM_BACKEND"] = args.backend
    text_model = args.model or get_model_for_task("text_generation")
    # When no --model override, rotate through full free pool inside call_llm
    use_rotation = args.model is None
    if args.backend == "openrouter":
        get_api_key()

    # Texts land under texts/technical/<source>/ via text_abspath
    print(f"[*] Backend: {get_backend()}  model: {text_model}")
    print(f"[*] Models: {all_task_models()}")

    dataset = UnifiedDataset.load()
    rag = RagStore().index()

    records = dataset.with_gold()
    if args.source:
        records = [r for r in records if r.source == args.source]
    if args.split:
        try:
            splits = load_splits()
            split_ids = set(splits.get(args.split, []))
            records = [r for r in records if r.id in split_ids]
        except FileNotFoundError:
            from eer.splits import build_splits, save_splits
            splits = build_splits(dataset)
            save_splits(splits)
            split_ids = set(splits.get(args.split, []))
            records = [r for r in records if r.id in split_ids]
    if args.limit:
        records = records[: args.limit]

    if args.min_size > 0:
        filtered = []
        for r in records:
            g = r.to_graph()
            if len(g.entities) + len(g.relationships) >= args.min_size:
                filtered.append(r)
        print(f"[*] min-size={args.min_size}: {len(filtered)}/{len(records)} schemas")
        records = filtered

    with open(INDEX_PATH, encoding="utf-8") as f:
        index = json.load(f)
    id_map = {r["id"]: r for r in index["records"]}

    todo = [
        r for r in records
        if args.force or not _has_llm_text(r.id, id_map)
    ]
    print(f"[*] Generating text for {len(todo)}/{len(records)} schemas...")

    ok, fail = 0, 0
    for i, rec in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {rec.id}...")
        graph = rec.to_graph()
        best_text, best_channel, best_register = None, {}, ""
        for reg in REGISTERS[: args.pool_size]:
            try:
                cand = generate_text_llm(
                    graph, register=reg, rag=rag,
                    model=None if use_rotation else text_model,
                )
                best_text, best_channel, best_register = cand.text, cand.channel, cand.register
                break  # one good text per schema
            except Exception as exc:
                print(f"    [WARN] register={reg}: {exc}")

        if not best_text:
            print(f"  [FAIL] {rec.id}")
            fail += 1
            continue

        text_file = text_abspath(PROJECT_ROOT / "Dataset", rec.id, "technical")
        text_file.parent.mkdir(parents=True, exist_ok=True)
        text_file.write_text(best_text.strip() + "\n", encoding="utf-8")

        if rec.id in id_map:
            id_map[rec.id]["text_path"] = text_relpath(rec.id, "technical")
            id_map[rec.id]["text_model"] = cand.register if use_rotation else text_model
            if use_rotation:
                id_map[rec.id]["text_model_used"] = get_model_for_task("text_generation")
            id_map[rec.id]["text_register"] = best_register
            id_map[rec.id]["channel_params"] = best_channel

        index["records"] = list(id_map.values())
        index["text_generation_model"] = text_model
        with open(INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        ok += 1

    print(f"\n[*] Done: {ok} ok, {fail} failed → {TEXTS_DIR}")


if __name__ == "__main__":
    main()
