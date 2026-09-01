#!/usr/bin/env python3
"""
Generate human-style NL texts (layperson voice) for gold ERD schemas.

Keeps existing Dataset/texts/ unchanged. Writes to Dataset/texts_human/.
Uses OpenRouter free models with rotation.

Usage:
    python3 generate_human_texts.py --limit 3     # smoke test
    python3 generate_human_texts.py               # all 327 gold schemas
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.human_text_generator import generate_human_text_llm
from eer.llm_client import get_backend, get_api_key
from eer.openrouter_models import get_model_for_task, all_task_models
from eer.rag_store import RagStore
from eer.splits import load_splits
from eer.text_layout import text_abspath, text_relpath

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = PROJECT_ROOT / "Dataset" / "index.json"


def _load_technical_reference(record_id: str) -> str | None:
    """Optional: pass existing technical text so model avoids that register."""
    path = text_abspath(PROJECT_ROOT / "Dataset", record_id, "technical")
    if path.exists() and path.stat().st_size > 80:
        return path.read_text(encoding="utf-8").strip()
    return None


def _has_human_text(record_id: str) -> bool:
    path = text_abspath(PROJECT_ROOT / "Dataset", record_id, "human")
    return path.exists() and path.stat().st_size > 80


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-style text generation (OpenRouter)")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--source", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-technical-ref", action="store_true",
                        help="Do not pass existing technical text as anti-style reference")
    parser.add_argument("--backend", default=os.environ.get("LLM_BACKEND", "openrouter"))
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="Only schemas with entity+relationship count >= this (hard diagrams)",
    )
    args = parser.parse_args()

    os.environ["LLM_BACKEND"] = args.backend
    if args.backend == "openrouter":
        get_api_key()

    print(f"[*] Backend: {get_backend()}  human-style → Dataset/texts/human/{{source}}/")
    print(f"[*] Models: {all_task_models()}")
    print("[*] Technical texts preserved under Dataset/texts/technical/")

    dataset = UnifiedDataset.load()
    rag = RagStore().index()

    records = dataset.with_gold()
    if args.source:
        records = [r for r in records if r.source == args.source]
    if args.split:
        try:
            splits = load_splits()
            records = [r for r in records if r.id in set(splits.get(args.split, []))]
        except FileNotFoundError:
            from eer.splits import build_splits, save_splits
            splits = build_splits(dataset)
            save_splits(splits)
            records = [r for r in records if r.id in set(splits.get(args.split, []))]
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

    todo = [r for r in records if args.force or not _has_human_text(r.id)]
    print(f"[*] Generating human-style text for {len(todo)}/{len(records)} schemas...")

    ok, fail = 0, 0
    for i, rec in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {rec.id}...")
        graph = rec.to_graph()
        tech_ref = None if args.no_technical_ref else _load_technical_reference(rec.id)
        try:
            cand = generate_human_text_llm(
                graph,
                rec.id,
                rag=rag,
                model=args.model,
                technical_reference=tech_ref,
            )
        except Exception as exc:
            print(f"  [FAIL] {rec.id}: {exc}")
            fail += 1
            continue

        out = text_abspath(PROJECT_ROOT / "Dataset", rec.id, "human")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(cand.text.strip() + "\n", encoding="utf-8")

        if rec.id in id_map:
            id_map[rec.id]["text_path_human"] = text_relpath(rec.id, "human")
            id_map[rec.id]["text_voice_human"] = cand.voice
            id_map[rec.id]["text_tier_human"] = "synthetic_on_real_graph_layperson"
            id_map[rec.id]["channel_params_human"] = cand.channel
            id_map[rec.id]["generation_method_human"] = "llm_rag_human"

        index["records"] = list(id_map.values())
        index["text_generation_human"] = "llm_rag_human_layperson"
        with open(INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        ok += 1

    print(f"\n[*] Done: {ok} ok, {fail} failed → Dataset/texts/human/")


if __name__ == "__main__":
    main()
