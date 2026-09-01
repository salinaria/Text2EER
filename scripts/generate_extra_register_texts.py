#!/usr/bin/env python3
"""
Fill missing technical texts, then write extra register paraphrases.

Extra registers are additional *text instances* of existing gold graphs, not new
gold schemas. They land under Dataset/texts/variants/{register}/{source}/.

Usage::
    LLM_BACKEND=openrouter python3 -u generate_extra_register_texts.py
    python3 -u generate_extra_register_texts.py --registers textbook_case,forum_post
    python3 -u generate_extra_register_texts.py --fill-missing-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.llm_client import get_api_key, get_backend
from eer.llm_text_generator import generate_text_llm
from eer.openrouter_models import all_task_models
from eer.rag_store import RagStore
from eer.text_layout import text_abspath, text_relpath

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "Dataset"
INDEX_PATH = DATASET / "index.json"
GRAPH_SOURCES = {"books", "internet", "benchmark", "generated_hard", "case_studies"}
DEFAULT_REGISTERS = ["textbook_case", "forum_post"]


def _is_good_text(path: Path, min_size: int = 80) -> bool:
    return path.exists() and path.stat().st_size > min_size


def variant_path(record_id: str, register: str) -> Path:
    """Dataset path for an extra-register instance of an existing gold schema."""
    from eer.text_layout import source_from_id

    src = source_from_id(record_id)
    return DATASET / "texts" / "variants" / register / src / f"{record_id}.txt"


def fill_missing_technical(records, rag, force: bool = False) -> dict:
    """Write technical channel texts for graph-derived gold with missing/short files."""
    todo = []
    for rec in records:
        path = text_abspath(DATASET, rec.id, "technical")
        if force or not _is_good_text(path):
            todo.append(rec)
    print(f"[*] Missing/short technical: {len(todo)}", flush=True)
    ok = fail = 0
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    id_map = {r["id"]: r for r in index["records"]}
    for i, rec in enumerate(todo, 1):
        print(f"  [tech {i}/{len(todo)}] {rec.id}", flush=True)
        try:
            cand = generate_text_llm(rec.to_graph(), register="project_brief", rag=rag, model=None)
        except Exception as exc:
            print(f"    FAIL: {exc}", flush=True)
            fail += 1
            continue
        path = text_abspath(DATASET, rec.id, "technical")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cand.text.strip() + "\n", encoding="utf-8")
        if rec.id in id_map:
            id_map[rec.id]["text_path"] = text_relpath(rec.id, "technical")
            id_map[rec.id]["text_register"] = cand.register
        index["records"] = list(id_map.values())
        INDEX_PATH.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
        ok += 1
    return {"ok": ok, "fail": fail, "n_todo": len(todo)}


def _append_manifest(man_path: Path, row: dict) -> None:
    """Append one manifest row with an exclusive lock so parallel workers can share the file."""
    man_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with man_path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(line)
        f.flush()


def generate_variants(records, rag, registers, force: bool, limit: int) -> dict:
    """Write extra register paraphrases without touching technical/human files."""
    jobs = []
    for rec in records:
        for reg in registers:
            dest = variant_path(rec.id, reg)
            if force or not _is_good_text(dest):
                jobs.append((rec, reg, dest))
    if limit:
        jobs = jobs[:limit]
    print(f"[*] Extra-register jobs: {len(jobs)} registers={registers}", flush=True)
    ok = fail = 0
    man_path = DATASET / "texts" / "variants" / "manifest.jsonl"
    done_keys = set()
    if man_path.exists():
        for line in man_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("ok"):
                done_keys.add((m.get("id"), m.get("register")))
    for i, (rec, reg, dest) in enumerate(jobs, 1):
        if (rec.id, reg) in done_keys and dest.exists() and not force:
            print(f"  [{i}/{len(jobs)}] {rec.id} {reg} SKIP", flush=True)
            ok += 1
            continue
        print(f"  [{i}/{len(jobs)}] {rec.id} register={reg}", flush=True)
        try:
            cand = generate_text_llm(rec.to_graph(), register=reg, rag=rag, model=None)
        except Exception as exc:
            print(f"    FAIL: {exc}", flush=True)
            fail += 1
            _append_manifest(
                man_path, {"id": rec.id, "register": reg, "ok": False, "error": str(exc)[:300]}
            )
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(cand.text.strip() + "\n", encoding="utf-8")
        _append_manifest(
            man_path,
            {
                "id": rec.id,
                "register": reg,
                "ok": True,
                "path": str(dest.relative_to(DATASET)),
                "n_chars": len(cand.text),
            },
        )
        ok += 1
    return {"ok": ok, "fail": fail, "n_jobs": len(jobs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registers", default=",".join(DEFAULT_REGISTERS))
    ap.add_argument("--source", default="")
    ap.add_argument("--limit", type=int, default=0, help="Max extra-register jobs (0=all)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fill-missing-only", action="store_true")
    ap.add_argument("--skip-missing", action="store_true")
    args = ap.parse_args()

    os.environ["LLM_BACKEND"] = os.environ.get("LLM_BACKEND", "openrouter")
    get_api_key()
    print(f"[*] Backend {get_backend()} models={all_task_models()}", flush=True)

    ds = UnifiedDataset.load()
    records = [r for r in ds.with_gold() if r.source in GRAPH_SOURCES]
    if args.source:
        records = [r for r in records if r.source == args.source]
    rag = RagStore().index()

    tech = {"ok": 0, "fail": 0, "n_todo": 0}
    if not args.skip_missing:
        tech = fill_missing_technical(records, rag, force=False)
    variants = {"ok": 0, "fail": 0, "n_jobs": 0}
    if not args.fill_missing_only:
        regs = [x.strip() for x in args.registers.split(",") if x.strip()]
        variants = generate_variants(records, rag, regs, args.force, args.limit)
    print(f"[*] technical fill {tech}  variants {variants}", flush=True)


if __name__ == "__main__":
    main()
