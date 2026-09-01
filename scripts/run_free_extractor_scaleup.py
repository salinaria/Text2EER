#!/usr/bin/env python3
"""
Free-extractor scale-up on graph-derived texts, including extra-register instances.

Does not re-run GPT-pinned FEV. Writes pipelines under
Experiments/text-to-eerd/<slug>/scale_expanded/.

Usage::
    python3 -u run_free_extractor_scaleup.py --limit 20
    python3 -u run_free_extractor_scaleup.py --channels technical,human,variants
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.decomposed import score_decomposed
from eer.extractor import save_extractor_output
from eer.openrouter_models import FREE_EXTRACTOR_MODELS
from eer.pipeline import run_full_pipeline
from eer.text_layout import text_abspath

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"
# Free pool must rotate; do not pin GPT.
os.environ.pop("OPENROUTER_PIN_MODEL", None)

RESEARCH = Path(__file__).resolve().parents[1]
DATASET = RESEARCH / "Dataset"
PIPE = RESEARCH / "Experiments" / "text-to-eerd"
EVAL = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "free_scaleup"
GRAPH_SOURCES = {"books", "internet", "benchmark", "generated_hard"}


def iter_text_jobs(records, channels: List[str]) -> List[Tuple[Any, str, str, Path]]:
    """Yield (record, channel_label, instance_id, text_path) for existing files."""
    jobs = []
    for rec in records:
        if rec.source not in GRAPH_SOURCES:
            continue
        if "technical" in channels:
            p = text_abspath(DATASET, rec.id, "technical")
            if p.exists() and p.stat().st_size > 80:
                jobs.append((rec, "technical", rec.id, p))
        if "human" in channels:
            p = text_abspath(DATASET, rec.id, "human")
            if p.exists() and p.stat().st_size > 80:
                jobs.append((rec, "human", rec.id + "::human", p))
        if "variants" in channels:
            var_root = DATASET / "texts" / "variants"
            if var_root.exists():
                for p in var_root.glob(f"**/{rec.id}.txt"):
                    if p.stat().st_size > 80:
                        register = p.parent.parent.name
                        jobs.append((rec, f"variant:{register}", f"{rec.id}::{register}", p))
    return jobs


def already_extracted(out_dir: Path, instance_id: str) -> bool:
    pipe = out_dir / instance_id.replace("::", "__") / "pipeline.json"
    if not pipe.exists():
        return False
    try:
        data = json.loads(pipe.read_text(encoding="utf-8"))
    except Exception:
        return False
    model = (data.get("extractor_model") or data.get("model") or "").lower()
    return model not in ("", "mock")


def score_pair(gold, pred) -> Dict[str, float]:
    dec = score_decomposed(pred, gold)
    proc = score_procedural_application(pred, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channels", default="technical,human,variants")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--source", default="")
    ap.add_argument("--skip-existing-channels", default="technical,human",
                    help="Skip instances whose canonical technical/human extract already exists in all_ready")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ds = UnifiedDataset.load()
    records = [r for r in ds.with_gold() if r.source in GRAPH_SOURCES]
    if args.source:
        records = [r for r in records if r.source == args.source]
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    jobs = iter_text_jobs(records, channels)
    # Prefer new variant instances; still extract missing technical.
    if args.limit:
        jobs = jobs[: args.limit]

    primary = os.environ.get("OPENROUTER_EXTRACTOR_MODEL") or FREE_EXTRACTOR_MODELS[0]
    slug = "free_pool"
    out_dir = PIPE / slug / "scale_expanded"
    out_dir.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)
    summary_path = EVAL / "extract_summary.jsonl"
    print(f"[*] {len(jobs)} text instances → {out_dir} (preferred={primary})", flush=True)

    n_ok = n_skip = n_fail = 0
    scores_by_channel: Dict[str, List[Dict[str, float]]] = {}
    for i, (rec, channel, instance_id, path) in enumerate(jobs, 1):
        inst_dir = out_dir / instance_id.replace("::", "__")
        if not args.force and already_extracted(out_dir, instance_id):
            print(f"  [{i}/{len(jobs)}] {instance_id} SKIP", flush=True)
            n_skip += 1
            continue
        text = path.read_text(encoding="utf-8")
        print(f"  [{i}/{len(jobs)}] {instance_id} ({channel})...", flush=True)
        t0 = time.time()
        try:
            full = run_full_pipeline(text, model=None)
            inst_dir.mkdir(parents=True, exist_ok=True)
            (inst_dir / "pipeline.json").write_text(
                json.dumps(full.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            save_extractor_output(full.extractor, str(inst_dir / "extractor_raw.json"))
            gold = rec.to_graph()
            sc = score_pair(gold, full.pipeline.graph)
            scores_by_channel.setdefault(channel, []).append(sc)
            row = {
                "id": rec.id,
                "instance_id": instance_id,
                "channel": channel,
                "ok": True,
                "elapsed_s": round(time.time() - t0, 1),
                "extractor_model": full.extractor.model,
                **sc,
            }
            n_ok += 1
            print(
                f"    ok node={sc['node_f1']:.3f} model={full.extractor.model}",
                flush=True,
            )
        except Exception as exc:
            row = {
                "id": rec.id,
                "instance_id": instance_id,
                "channel": channel,
                "ok": False,
                "error": str(exc)[:300],
            }
            n_fail += 1
            print(f"    FAIL: {exc}", flush=True)
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def avg(rows: List[Dict[str, float]], key: str) -> float:
        xs = [r[key] for r in rows]
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    means = {
        ch: {
            "n": len(rows),
            "node_f1": avg(rows, "node_f1"),
            "edge_f1": avg(rows, "edge_f1"),
            "procedural": avg(rows, "procedural"),
        }
        for ch, rows in scores_by_channel.items()
    }
    payload = {"n_ok": n_ok, "n_skip": n_skip, "n_fail": n_fail, "means": means}
    (EVAL / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[*] done", json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
