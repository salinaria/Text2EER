#!/usr/bin/env python3
"""
Direct extraction on graph-derived technical text (books + internet + benchmark)
using a local Ollama model, then offline eval for the RQ1 generated column.

Usage (on exxact-bridge with private Ollama already up)::

    LLM_BACKEND=ollama OLLAMA_MODEL=gemma3:27b OLLAMA_HOST=http://127.0.0.1:11454 \\
        python3 -u run_ollama_generated_326.py

    # smoke test
    LIMIT=3 python3 -u run_ollama_generated_326.py --limit 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Must be set before any eer / scale_sequence import that touches the LLM client.
os.environ.setdefault("LLM_BACKEND", "ollama")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_scale_sequence as rs  # noqa: E402

rs.os.environ["LLM_BACKEND"] = "ollama"

from eer import UnifiedDataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "gemma3:27b"))
    parser.add_argument("--subdir", default=os.environ.get("SUBDIR", "generated_direct100"))
    parser.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "100")))
    parser.add_argument("--no-skip", action="store_true", help="Re-extract existing pipes")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    model = args.model
    slug = rs.model_slug(model)
    label = f"{slug}_{args.subdir}"
    pipe_dir = rs.PIPE_ROOT / slug / args.subdir

    ds = UnifiedDataset.load()
    records = rs.ready_records(ds, ("books", "internet", "benchmark"))
    if args.limit:
        records = records[: args.limit]

    print(
        f"[ollama-326] model={model} host={os.environ.get('OLLAMA_HOST', 'default')} "
        f"n={len(records)} pipe={pipe_dir}",
        flush=True,
    )

    rs.phase_extract(
        records,
        model,
        args.subdir,
        fallback=None,
        skip_existing=not args.no_skip,
        limit=0,
        order="small-first",
    )

    if args.extract_only:
        return

    summary = rs.phase_eval(records, pipe_dir, label)
    methods = summary.get("methods") or {}
    decomp = (methods.get("decomposed_scoring") or {}).get("means") or {}
    proc_block = (methods.get("declarative_procedural") or {}).get("means") or {}
    if not decomp or "procedural.procedural_accuracy" not in proc_block:
        print("[warn] eval produced no scored records; skipping headline JSON", flush=True)
        return
    node = decomp["node_f1"]
    edge = decomp["edge_f1"]
    proc = proc_block["procedural.procedural_accuracy"]
    out = {
        "model": model,
        "label": label,
        "n_evaluated": summary.get("n_evaluated"),
        "node_f1": round(node, 3),
        "edge_f1": round(edge, 3),
        "eer_rc": round(proc, 3),
    }
    print(json.dumps(out, indent=2), flush=True)
    (rs.SCALE_ROOT / f"{label}_headline.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
