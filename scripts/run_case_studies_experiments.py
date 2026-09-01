#!/usr/bin/env python3
"""
Run the full extract → eval → (optional) Q2 suite on case_studies texts.

Writes pipes under::
    Experiments/text-to-eerd/<model_slug>/case_studies_54/
and evals under::
    Experiments/eval_methods/scale_up/<model_slug>_case_studies_54/

Usage::
    python3 -u run_case_studies_experiments.py --phase all
    python3 -u run_case_studies_experiments.py --phase extract --models free,llama,gemini,qwen,gpt
    python3 -u run_case_studies_experiments.py --phase eval --models free,gemini
    python3 -u run_case_studies_experiments.py --phase q2 --models gemini
    python3 -u run_case_studies_experiments.py --phase all --limit 3   # smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from run_scale_sequence import (
    FREE_FALLBACK,
    FREE_MODEL,
    LLAMA_MODEL,
    STRONG_MODELS,
    model_slug,
    phase_eval,
    phase_extract,
    ready_records,
)

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
CODES = Path(__file__).resolve().parent
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
SCALE_ROOT = RESEARCH / "Experiments" / "eval_methods" / "scale_up"
OUT_META = RESEARCH / "Experiments" / "eval_methods" / "case_studies_experiments"
SUBDIR = "case_studies_54"

MODEL_KEYS: Dict[str, str] = {
    "free": FREE_MODEL,
    "llama": LLAMA_MODEL,
    **STRONG_MODELS,
}


def resolve_models(spec: str) -> List[Tuple[str, str]]:
    """Parse comma model keys into (key, openrouter_id) pairs."""
    keys = [k.strip() for k in spec.split(",") if k.strip()]
    if keys == ["all"]:
        keys = list(MODEL_KEYS.keys())
    out = []
    for k in keys:
        if k not in MODEL_KEYS:
            raise SystemExit(f"Unknown model key {k!r}; choose from {list(MODEL_KEYS)}")
        out.append((k, MODEL_KEYS[k]))
    return out


def write_ids_file(records) -> Path:
    """Write case_studies ids for Q2 --ids-file."""
    OUT_META.mkdir(parents=True, exist_ok=True)
    path = OUT_META / "case_studies_ids.json"
    path.write_text(json.dumps([r.id for r in records], indent=2) + "\n")
    return path


def run_q2(model: str, ids_file: Path, limit: int = 0) -> None:
    """Invoke Q2 verify-refine against case_studies_54 pipes."""
    cmd = [
        sys.executable,
        "-u",
        str(CODES / "run_q2_verify_refine.py"),
        "--model",
        model,
        "--ids-file",
        str(ids_file),
        "--pipe-subdir",
        SUBDIR,
        "--out-subdir",
        SUBDIR,
        "--resume",
        "--always-refine",
    ]
    if limit:
        cmd.extend(["--limit", str(limit)])
    print(f"[q2] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(CODES), check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        default="all",
        choices=["all", "extract", "eval", "q2", "summary"],
    )
    ap.add_argument(
        "--models",
        default="free,llama,gemini,qwen,gpt",
        help="Comma keys: free,llama,gemini,qwen,gpt or all",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--skip-q2", action="store_true")
    args = ap.parse_args()

    dataset = UnifiedDataset.load()
    records = ready_records(dataset, ("case_studies",))
    records = sorted(records, key=lambda r: r.id)
    if args.limit:
        records = records[: args.limit]
    print(f"[*] case_studies ready n={len(records)} subdir={SUBDIR}", flush=True)
    ids_file = write_ids_file(records)
    OUT_META.mkdir(parents=True, exist_ok=True)

    models = resolve_models(args.models)
    t0 = time.time()
    extract_summaries = []
    eval_summaries = []

    if args.phase in ("all", "extract"):
        for key, model in models:
            print(f"\n===== EXTRACT {key} ({model}) =====", flush=True)
            fallback = FREE_FALLBACK if key == "free" else None
            summary = phase_extract(
                records,
                model,
                SUBDIR,
                fallback=fallback,
                skip_existing=not args.no_skip,
                limit=0,  # already limited above
                order="small-first",
            )
            extract_summaries.append({"key": key, **summary})
            (OUT_META / f"extract_{key}.json").write_text(
                json.dumps(extract_summaries[-1], indent=2) + "\n"
            )

    if args.phase in ("all", "eval"):
        for key, model in models:
            slug = model_slug(model)
            pipe_dir = PIPE_ROOT / slug / SUBDIR
            label = f"{slug}_{SUBDIR}"
            print(f"\n===== EVAL {key} → {label} =====", flush=True)
            if not pipe_dir.exists():
                print(f"[warn] missing pipe dir {pipe_dir}", flush=True)
                continue
            summary = phase_eval(records, pipe_dir, label)
            eval_summaries.append({"key": key, "label": label, **summary})

    if args.phase in ("all", "q2") and not args.skip_q2:
        # Prefer gemini; also allow explicit model list
        # Allow any requested model key that has pipes (incl. llama).
        q2_models = [m for k, m in models]
        if not q2_models:
            q2_models = [STRONG_MODELS["gemini"]]
        for model in q2_models:
            # Only run Q2 if pipes exist
            slug = model_slug(model)
            if not (PIPE_ROOT / slug / SUBDIR).exists():
                print(f"[q2 skip] no pipes for {model}", flush=True)
                continue
            run_q2(model, ids_file, limit=args.limit)

    # Compact comparison summary across models
    if args.phase in ("all", "eval", "summary"):
        rows = []
        for key, model in models:
            slug = model_slug(model)
            path = SCALE_ROOT / f"{slug}_{SUBDIR}" / "summary.json"
            if not path.exists():
                continue
            s = json.loads(path.read_text())
            means = (s.get("aggregate") or s.get("means") or {})
            # suite aggregate shapes vary; pull common keys
            def dig(d, path_s):
                cur = d
                for p in path_s.split("."):
                    if not isinstance(cur, dict):
                        return None
                    cur = cur.get(p)
                return cur

            node = dig(s, "methods.decomposed_scoring.node_f1.mean") or dig(
                s, "aggregate.decomposed_scoring.node_f1"
            )
            edge = dig(s, "methods.decomposed_scoring.edge_f1.mean") or dig(
                s, "aggregate.decomposed_scoring.edge_f1"
            )
            proc = dig(
                s, "methods.declarative_procedural.procedural.procedural_accuracy.mean"
            ) or dig(s, "methods.declarative_procedural.procedural_accuracy.mean")
            rows.append(
                {
                    "key": key,
                    "model": model,
                    "n_evaluated": s.get("n_evaluated"),
                    "node_f1": node,
                    "edge_f1": edge,
                    "procedural_accuracy": proc,
                    "summary_path": str(path),
                }
            )
        comparison = {
            "n_records": len(records),
            "subdir": SUBDIR,
            "elapsed_sec": round(time.time() - t0, 1),
            "extract": extract_summaries,
            "models": rows,
        }
        (OUT_META / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(json.dumps(comparison, indent=2), flush=True)
        print(f"[ok] meta → {OUT_META}", flush=True)


if __name__ == "__main__":
    main()
