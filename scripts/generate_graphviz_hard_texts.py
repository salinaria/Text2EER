#!/usr/bin/env python3
"""
Generate technical + human NL texts for Graphviz-JSON hard schemas.

Source gold (not in the books/internet index band)::
    Research/Dataset/Generated/Graphviz-JSON/hard/*.json

Writes::
    Dataset/texts/technical/generated_hard/<id>.txt
    Dataset/texts/human/generated_hard/<id>.txt

Also upserts slim index.json records (source=generated_hard).

Uses the cheap OpenRouter chat pool (task=text_generation_cheap).

Usage::
    python3 generate_graphviz_hard_texts.py --limit 3          # smoke
    python3 generate_graphviz_hard_texts.py                   # all ~199
    python3 generate_graphviz_hard_texts.py --force           # overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer.env_loader import load_dotenv
from eer.human_text_generator import generate_human_text_llm
from eer.llm_client import get_api_key, get_backend
from eer.llm_text_generator import generate_text_llm
from eer.normalize import normalize_ground_truth
from eer.openrouter_models import all_task_models, get_model_pool
from eer.rag_store import RagStore

load_dotenv()
os.environ.setdefault("LLM_BACKEND", "openrouter")
os.environ["OPENROUTER_USE_CHEAP_TEXT"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARD_DIR = PROJECT_ROOT / "Dataset" / "Generated" / "Graphviz-JSON" / "hard"
INDEX_PATH = PROJECT_ROOT / "Dataset" / "index.json"
OUT_DIR = PROJECT_ROOT / "Experiments" / "eval_methods" / "graphviz_hard_text_gen"
TECH_ROOT = PROJECT_ROOT / "Dataset" / "texts" / "technical" / "generated_hard"
HUMAN_ROOT = PROJECT_ROOT / "Dataset" / "texts" / "human" / "generated_hard"


def slug_id(stem: str) -> str:
    """Stable record id from filename stem."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return f"generated-hard-{s}"


def load_graph(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    return normalize_ground_truth(raw, source="generated_hard", source_id=path.stem)


def upsert_index(record: dict) -> None:
    data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    records = data.get("records") or []
    by_id = {r["id"]: r for r in records}
    by_id[record["id"]] = {**by_id.get(record["id"], {}), **record}
    data["records"] = list(by_id.values())
    data["version"] = data.get("version") or "3.0"
    INDEX_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tech-only", action="store_true")
    ap.add_argument("--human-only", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.35)
    ap.add_argument("--model", default=None, help="Pin one OpenRouter model (else cheap pool)")
    args = ap.parse_args()

    get_api_key()
    TECH_ROOT.mkdir(parents=True, exist_ok=True)
    HUMAN_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(HARD_DIR.glob("*.json"))
    if args.limit > 0:
        files = files[: args.limit]

    print(f"[*] backend={get_backend()}  hard_files={len(files)}", flush=True)
    print(f"[*] cheap pool={get_model_pool('text_generation_cheap')[:5]}…", flush=True)
    print(f"[*] tasks={all_task_models()}", flush=True)

    rag = RagStore().index()
    summary = {
        "n_files": len(files),
        "tech_ok": 0,
        "human_ok": 0,
        "tech_skip": 0,
        "human_skip": 0,
        "fail": [],
    }
    do_tech = not args.human_only
    do_human = not args.tech_only

    log_path = OUT_DIR / "run.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== start n={len(files)} force={args.force} ===\n")

        for i, path in enumerate(files, 1):
            rid = slug_id(path.stem)
            tech_path = TECH_ROOT / f"{rid}.txt"
            human_path = HUMAN_ROOT / f"{rid}.txt"
            print(f"[{i}/{len(files)}] {path.name} → {rid}", flush=True)

            try:
                graph = load_graph(path)
            except Exception as exc:
                msg = f"PARSE {path.name}: {exc}"
                print(f"  [FAIL] {msg}", flush=True)
                summary["fail"].append(msg)
                log.write(msg + "\n")
                continue

            row = {
                "id": rid,
                "source": "generated_hard",
                "schema_path": f"Dataset/Generated/Graphviz-JSON/hard/{path.name}",
                "text_path": f"texts/technical/generated_hard/{rid}.txt",
                "text_path_human": f"texts/human/generated_hard/{rid}.txt",
                "n_entities": len(graph.entities),
                "n_relationships": len(graph.relationships),
            }

            # --- technical ---
            if do_tech:
                need = args.force or not tech_path.exists() or tech_path.stat().st_size < 80
                if not need:
                    summary["tech_skip"] += 1
                    print("  tech skip (exists)", flush=True)
                else:
                    try:
                        cand = generate_text_llm(
                            graph,
                            register="project_brief",
                            rag=rag,
                            model=args.model,
                            temperature=0.7,
                        )
                        # route through cheap pool: monkey via task override
                        tech_path.write_text(cand.text.strip() + "\n", encoding="utf-8")
                        row["text_model"] = args.model or "pool:text_generation_cheap"
                        row["text_register"] = cand.register
                        row["channel_params"] = cand.channel
                        summary["tech_ok"] += 1
                        print(f"  tech ok ({len(cand.text.split())} tok)", flush=True)
                    except Exception as exc:
                        msg = f"TECH {rid}: {exc}"
                        print(f"  [FAIL] {msg}", flush=True)
                        summary["fail"].append(msg)
                        log.write(msg + "\n")

            # --- human ---
            if do_human:
                need = args.force or not human_path.exists() or human_path.stat().st_size < 80
                if not need:
                    summary["human_skip"] += 1
                    print("  human skip (exists)", flush=True)
                else:
                    try:
                        tech_ref = (
                            tech_path.read_text(encoding="utf-8").strip()
                            if tech_path.exists()
                            else None
                        )
                        cand = generate_human_text_llm(
                            graph,
                            record_id=rid,
                            rag=rag,
                            model=args.model,
                            technical_reference=tech_ref,
                        )
                        human_path.write_text(cand.text.strip() + "\n", encoding="utf-8")
                        row["text_voice_human"] = cand.voice
                        row["generation_method_human"] = "llm_rag_human_layperson"
                        summary["human_ok"] += 1
                        print(f"  human ok ({len(cand.text.split())} tok)", flush=True)
                    except Exception as exc:
                        msg = f"HUMAN {rid}: {exc}"
                        print(f"  [FAIL] {msg}", flush=True)
                        summary["fail"].append(msg)
                        log.write(msg + "\n")

            if tech_path.exists() or human_path.exists():
                upsert_index(row)

            time.sleep(args.sleep)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {TECH_ROOT}")
    print(f"[ok] → {HUMAN_ROOT}")
    print(f"[ok] → {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
