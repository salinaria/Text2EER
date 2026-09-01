#!/usr/bin/env python3
"""
Generate BOTH default (technical) and human-style texts for hard diagrams.

Hard = entity_count + relationship_count >= --min-size (default 15 = Large band).

Writes:
  Dataset/texts/technical/<source>/<id>.txt — technical
  Dataset/texts/human/<source>/<id>.txt     — layperson
Updates Dataset/index.json metadata for both.

Usage::
    python3 generate_hard_diagram_texts.py              # force regen all hard
    python3 generate_hard_diagram_texts.py --min-size 15
    python3 generate_hard_diagram_texts.py --also-gaps  # fill any missing tech/human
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
from eer.llm_client import get_api_key, get_backend
from eer.llm_text_generator import generate_text_llm
from eer.openrouter_models import all_task_models, get_model_for_task
from eer.rag_store import RagStore
from eer.text_layout import text_abspath, text_relpath

load_dotenv()
os.environ.setdefault("LLM_BACKEND", "openrouter")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = PROJECT_ROOT / "Dataset" / "index.json"
OUT_DIR = PROJECT_ROOT / "Experiments" / "eval_methods" / "hard_text_gen"


def schema_size(rec) -> int:
    g = rec.to_graph()
    return len(g.entities) + len(g.relationships)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-diagram dual text generation")
    parser.add_argument("--min-size", type=int, default=15, help="Hard threshold (default 15)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--source", default="books,internet")
    parser.add_argument(
        "--also-gaps",
        action="store_true",
        help="Also fill any gold schemas missing tech or human text (any size)",
    )
    parser.add_argument("--no-force-hard", action="store_true", help="Skip regen if text exists")
    parser.add_argument("--tech-only", action="store_true")
    parser.add_argument("--human-only", action="store_true")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    get_api_key()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sources = {s.strip() for s in args.source.split(",") if s.strip()}
    dataset = UnifiedDataset.load()
    rag = RagStore().index()

    gold = [r for r in dataset.with_gold() if r.source in sources]
    hard = [r for r in gold if schema_size(r) >= args.min_size]
    hard.sort(key=lambda r: -schema_size(r))

    gap_ids = set()
    if args.also_gaps:
        for r in gold:
            tech = text_abspath(PROJECT_ROOT / "Dataset", r.id, "technical")
            hum = text_abspath(PROJECT_ROOT / "Dataset", r.id, "human")
            if not tech.exists() or tech.stat().st_size < 80:
                gap_ids.add(r.id)
            if not hum.exists() or hum.stat().st_size < 80:
                gap_ids.add(r.id)
        gaps = [r for r in gold if r.id in gap_ids]
    else:
        gaps = []

    # Union hard + gaps (dedupe, hard first)
    seen = set()
    todo = []
    for r in hard + gaps:
        if r.id in seen:
            continue
        seen.add(r.id)
        todo.append(r)
    if args.limit:
        todo = todo[: args.limit]

    print(f"[*] Backend={get_backend()} models={all_task_models()}")
    print(f"[*] Hard (>= {args.min_size}): {len(hard)} | gaps: {len(gaps)} | todo: {len(todo)}")

    with open(INDEX_PATH, encoding="utf-8") as f:
        index = json.load(f)
    id_map = {r["id"]: r for r in index["records"]}

    do_tech = not args.human_only
    do_human = not args.tech_only
    force_hard = not args.no_force_hard
    hard_ids = {r.id for r in hard}

    summary = {"tech_ok": 0, "tech_fail": 0, "human_ok": 0, "human_fail": 0, "records": []}
    text_model = args.model or get_model_for_task("text_generation")

    for i, rec in enumerate(todo, 1):
        size = schema_size(rec)
        is_hard = rec.id in hard_ids
        force = force_hard and is_hard
        print(f"\n[{i}/{len(todo)}] {rec.id} size={size} hard={is_hard}", flush=True)
        graph = rec.to_graph()
        row = {"id": rec.id, "size": size, "hard": is_hard}

        # --- default / technical ---
        tech_path = text_abspath(PROJECT_ROOT / "Dataset", rec.id, "technical")
        need_tech = do_tech and (force or not tech_path.exists() or tech_path.stat().st_size < 80)
        if need_tech:
            try:
                cand = generate_text_llm(
                    graph,
                    register="project_brief",
                    rag=rag,
                    model=args.model,  # None → pool rotation when omitted... use explicit or None
                )
                # regenerate_text_llm with model=None uses rotation via call_llm if we pass None
                tech_path.parent.mkdir(parents=True, exist_ok=True)
                tech_path.write_text(cand.text.strip() + "\n", encoding="utf-8")
                if rec.id in id_map:
                    id_map[rec.id]["text_path"] = text_relpath(rec.id, "technical")
                    id_map[rec.id]["text_model"] = cand.register
                    id_map[rec.id]["text_register"] = cand.register
                    id_map[rec.id]["channel_params"] = cand.channel
                    id_map[rec.id]["text_difficulty_band"] = (
                        "large" if size >= 15 else ("medium" if size >= 9 else "small")
                    )
                summary["tech_ok"] += 1
                row["tech"] = "ok"
                row["tech_len"] = len(cand.text)
                print(f"  tech OK ({len(cand.text)} chars, register={cand.register})", flush=True)
            except Exception as exc:
                summary["tech_fail"] += 1
                row["tech"] = f"fail: {exc}"[:200]
                print(f"  tech FAIL: {exc}", flush=True)
        else:
            row["tech"] = "skip"
            print("  tech SKIP", flush=True)

        # --- human / layperson ---
        hum_path = text_abspath(PROJECT_ROOT / "Dataset", rec.id, "human")
        need_human = do_human and (
            force or not hum_path.exists() or hum_path.stat().st_size < 80
        )
        if need_human:
            tech_ref = None
            if tech_path.exists() and tech_path.stat().st_size > 80:
                tech_ref = tech_path.read_text(encoding="utf-8").strip()
            try:
                cand = generate_human_text_llm(
                    graph,
                    rec.id,
                    rag=rag,
                    model=args.model,
                    technical_reference=tech_ref,
                )
                # Reject obvious prompt-leakage opens
                bad_prefixes = (
                    "we need to produce",
                    "okay so the task",
                    "here is a human-style",
                    "as a language model",
                )
                body = cand.text.strip()
                if body.lower().startswith(bad_prefixes):
                    raise ValueError(f"prompt leakage detected: {body[:80]}")
                hum_path.parent.mkdir(parents=True, exist_ok=True)
                hum_path.write_text(body + "\n", encoding="utf-8")
                if rec.id in id_map:
                    id_map[rec.id]["text_path_human"] = text_relpath(rec.id, "human")
                    id_map[rec.id]["text_voice_human"] = cand.voice
                    id_map[rec.id]["text_tier_human"] = "synthetic_on_real_graph_layperson"
                    id_map[rec.id]["channel_params_human"] = cand.channel
                    id_map[rec.id]["generation_method_human"] = "llm_rag_human"
                    id_map[rec.id]["text_difficulty_band"] = (
                        "large" if size >= 15 else ("medium" if size >= 9 else "small")
                    )
                summary["human_ok"] += 1
                row["human"] = "ok"
                row["human_len"] = len(body)
                print(f"  human OK ({len(body)} chars, voice={cand.voice})", flush=True)
            except Exception as exc:
                summary["human_fail"] += 1
                row["human"] = f"fail: {exc}"[:200]
                print(f"  human FAIL: {exc}", flush=True)
        else:
            row["human"] = "skip"
            print("  human SKIP", flush=True)

        summary["records"].append(row)
        index["records"] = list(id_map.values())
        with open(INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(
        f"\n[*] Done tech_ok={summary['tech_ok']} tech_fail={summary['tech_fail']} "
        f"human_ok={summary['human_ok']} human_fail={summary['human_fail']}"
    )
    print("[*] → Dataset/texts/{technical,human}/{source}/")
    print(f"[*] summary → {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
