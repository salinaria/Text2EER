#!/usr/bin/env python3
"""
Regenerate human-channel texts as paraphrases of technical texts.

Coverage-gated (soft core-triple recall ≈ technical). Cheap OpenRouter pool.

Usage::
    OPENROUTER_USE_CHEAP_TEXT=1 python3 regenerate_human_paraphrase.py --limit 5
    OPENROUTER_USE_CHEAP_TEXT=1 python3 regenerate_human_paraphrase.py \\
        --sources books,internet,benchmark,generated_hard --force
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.human_paraphrase import generate_human_paraphrase
from eer.text_layout import source_from_id, text_abspath, text_relpath

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
PROJECT = RESEARCH
DATASET = PROJECT / "Dataset"
INDEX_PATH = DATASET / "index.json"
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "human_paraphrase_regen"
BACKUP_ROOT = DATASET / "texts" / "human" / "_backup_pre_paraphrase"

DEFAULT_SOURCES = ("books", "internet", "benchmark", "generated_hard")


def load_index() -> List[dict]:
    data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return data.get("records") or data.get("data") or []


def save_index(records: List[dict]) -> None:
    """Write index preserving top-level list-or-dict shape."""
    raw = INDEX_PATH.read_text(encoding="utf-8")
    data = json.loads(raw)
    if isinstance(data, list):
        INDEX_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    data["records"] = records
    INDEX_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def upsert_index_fields(
    records: List[dict],
    by_id: Dict[str, dict],
    record_id: str,
    fields: Dict[str, Any],
) -> None:
    """Patch one in-memory index row with generation metadata."""
    row = by_id.get(record_id)
    if row is None:
        return
    row.update(fields)


def backup_human(human_path: Path, source: str, record_id: str) -> Optional[str]:
    """Copy existing human text to backup folder; return backup relpath."""
    if not human_path.exists() or human_path.stat().st_size < 20:
        return None
    dest_dir = BACKUP_ROOT / source
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{record_id}.txt"
    if not dest.exists():
        shutil.copy2(human_path, dest)
    return str(dest.relative_to(DATASET))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help="Comma-separated sources (default: all dual-text corpora)",
    )
    ap.add_argument("--limit", type=int, default=0, help="0 = all matching records")
    ap.add_argument("--force", action="store_true", help="Overwrite even if already paraphrase_v1")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=0.35)
    ap.add_argument("--model", default=None, help="Pin one model (else cheap pool)")
    args = ap.parse_args()

    want: Set[str] = {s.strip() for s in args.sources.split(",") if s.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OPENROUTER_USE_CHEAP_TEXT"] = os.environ.get("OPENROUTER_USE_CHEAP_TEXT", "1")

    ds = UnifiedDataset.load()
    filtered = []
    for r in ds.records:
        src = r.source if r.source in want else source_from_id(r.id)
        if src not in want:
            continue
        filtered.append(r)
    filtered.sort(key=lambda r: r.id)
    if args.limit and args.limit > 0:
        filtered = filtered[: args.limit]

    index_records = load_index()
    by_id = {r.get("id"): r for r in index_records if r.get("id")}

    print(
        f"[*] paraphrase regen n={len(filtered)} sources={sorted(want)} "
        f"force={args.force} cheap={os.environ.get('OPENROUTER_USE_CHEAP_TEXT')}",
        flush=True,
    )

    per_record: List[dict] = []
    fails: List[dict] = []
    summary: Dict[str, Any] = {
        "n_attempted": 0,
        "n_ok": 0,
        "n_accepted_gate": 0,
        "n_best_effort": 0,
        "n_skip": 0,
        "n_fail": 0,
        "by_source": {},
    }

    log_path = OUT_DIR / "run.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== start n={len(filtered)} force={args.force} ===\n")

        for i, rec in enumerate(filtered, 1):
            src = rec.source if rec.source in DEFAULT_SOURCES else source_from_id(rec.id)
            summary["n_attempted"] += 1
            summary.setdefault("by_source", {}).setdefault(
                src, {"ok": 0, "fail": 0, "skip": 0, "accepted": 0}
            )

            tech = rec.load_text(variant="technical") or ""
            if not tech.strip():
                msg = f"{rec.id}: missing technical text"
                print(f"[{i}/{len(filtered)}] FAIL {msg}", flush=True)
                fails.append({"id": rec.id, "error": msg})
                summary["n_fail"] += 1
                summary["by_source"][src]["fail"] += 1
                continue

            human_path = text_abspath(DATASET, rec.id, "human")
            meta = by_id.get(rec.id) or {}
            if (
                not args.force
                and meta.get("generation_method_human") == "paraphrase_of_tech_v1"
                and human_path.exists()
            ):
                print(f"[{i}/{len(filtered)}] {rec.id} skip (already v1)", flush=True)
                summary["n_skip"] += 1
                summary["by_source"][src]["skip"] += 1
                continue

            print(f"[{i}/{len(filtered)}] {rec.id} ({src})…", flush=True)
            try:
                gold = rec.to_graph()
            except Exception as exc:
                fails.append({"id": rec.id, "error": f"graph: {exc}"[:200]})
                summary["n_fail"] += 1
                summary["by_source"][src]["fail"] += 1
                print(f"  FAIL graph {exc}", flush=True)
                continue

            try:
                backup_human(human_path, src, rec.id)
                result = generate_human_paraphrase(
                    gold,
                    tech,
                    record_id=rec.id,
                    model=args.model,
                    max_attempts=args.max_attempts,
                )
                human_path.parent.mkdir(parents=True, exist_ok=True)
                human_path.write_text(result.text.strip() + "\n", encoding="utf-8")

                fields = {
                    "text_path_human": text_relpath(rec.id, "human"),
                    "generation_method_human": "paraphrase_of_tech_v1",
                    "noise_transforms": result.noise_transforms,
                    "coverage_gate": {
                        "accepted": result.accepted,
                        "attempts": result.attempts,
                        "tech_soft_recall": result.tech_soft_recall,
                        "human_soft_recall": result.human_soft_recall,
                        "human_literal_recall": result.human_literal_recall,
                    },
                    "channel_params_human": result.channel,
                }
                upsert_index_fields(index_records, by_id, rec.id, fields)

                row = {
                    "id": rec.id,
                    "source": src,
                    "n_words": len(result.text.split()),
                    **{k: v for k, v in result.to_dict().items() if k != "text"},
                    "text_preview": result.text[:240],
                }
                per_record.append(row)

                summary["n_ok"] += 1
                summary["by_source"][src]["ok"] += 1
                if result.accepted:
                    summary["n_accepted_gate"] += 1
                    summary["by_source"][src]["accepted"] += 1
                else:
                    summary["n_best_effort"] += 1

                print(
                    f"  {'PASS' if result.accepted else 'BEST'} "
                    f"soft {result.human_soft_recall:.3f} "
                    f"(tech {result.tech_soft_recall:.3f}) "
                    f"lit {result.human_literal_recall:.3f} "
                    f"tries={result.attempts} words={len(result.text.split())} "
                    f"noise={result.noise_transforms}",
                    flush=True,
                )
                log.write(
                    f"{rec.id} accepted={result.accepted} soft={result.human_soft_recall} "
                    f"tech={result.tech_soft_recall}\n"
                )
            except Exception as exc:
                fails.append({"id": rec.id, "error": str(exc)[:300]})
                summary["n_fail"] += 1
                summary["by_source"][src]["fail"] += 1
                print(f"  FAIL {exc}", flush=True)
                log.write(f"{rec.id} FAIL {exc}\n")

            if i % 5 == 0 or i == len(filtered):
                save_index(index_records)
                (OUT_DIR / "per_record.json").write_text(
                    json.dumps(per_record, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                (OUT_DIR / "fails.json").write_text(
                    json.dumps(fails, indent=2), encoding="utf-8"
                )
                (OUT_DIR / "summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
            time.sleep(args.sleep)

    save_index(index_records)
    summary["fails_head"] = fails[:30]
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "per_record.json").write_text(
        json.dumps(per_record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {OUT_DIR}")


if __name__ == "__main__":
    main()
