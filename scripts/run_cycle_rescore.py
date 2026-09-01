#!/usr/bin/env python3
"""
True cycle re-score with independent reconstructor (Confound A fix).

Reconstructor default: mistralai/mistral-nemo
Scope: strong-pilot 49 + hard-pair 38 tech texts

Usage::
    python3 run_cycle_rescore.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.cycle_consistency import score_cycle_consistency
from eer.eval_methods.rate_distortion import score_rate_distortion_point
from eer.eval_methods.signaling_game import score_signaling_game
from eer.extractor import extract_from_text
from eer.pipeline import canonicalize_and_validate

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "cycle_rescore"
RECON_MODEL = "mistralai/mistral-nemo"


def target_ids() -> List[str]:
    ids: Set[str] = set()
    sample = json.loads((EVAL / "strong_pilot" / "sample_ids.json").read_text())
    ids.update(sample["ids"])
    hard = json.loads((EVAL / "hard_text_gen" / "summary.json").read_text())
    for r in hard.get("records") or []:
        if r.get("hard") and r.get("tech") == "ok":
            ids.add(r["id"])
    return sorted(ids)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    ids = target_ids()
    out_path = OUT / "per_record.json"
    done = {}
    if out_path.exists():
        for row in json.loads(out_path.read_text()):
            if row.get("ok"):
                done[row["id"]] = row

    results: List[Dict[str, Any]] = list(done.values())
    print(f"[cycle] targets={len(ids)} already={len(done)} recon={RECON_MODEL}", flush=True)

    for i, rid in enumerate(ids, 1):
        if rid in done:
            print(f"  [{i}/{len(ids)}] {rid} SKIP", flush=True)
            continue
        rec = by_id.get(rid)
        if not rec:
            continue
        text = rec.load_text(variant="technical") or rec.load_text() or ""
        if not text:
            results.append({"id": rid, "ok": False, "error": "no text"})
            continue
        print(f"  [{i}/{len(ids)}] {rid} reconstruct...", flush=True)
        t0 = time.time()
        try:
            raw = extract_from_text(text, model=RECON_MODEL)
            graph = canonicalize_and_validate(raw.raw_json, source_text=text).graph
            gold = rec.to_graph()
            cycle = score_cycle_consistency(gold, graph, text)
            rd = score_rate_distortion_point(gold, graph, text)
            sig = score_signaling_game(gold, graph, text)
            row = {
                "id": rid,
                "ok": True,
                "reconstructor": RECON_MODEL,
                "elapsed_s": round(time.time() - t0, 1),
                "size": len(gold.entities) + len(gold.relationships),
                "difficulty": (
                    "small"
                    if len(gold.entities) + len(gold.relationships) <= 8
                    else (
                        "medium"
                        if len(gold.entities) + len(gold.relationships) <= 14
                        else "large"
                    )
                ),
                "cycle_consistency": cycle,
                "rate_distortion": rd,
                "signaling_game": sig,
            }
            print(f"    → cycle={cycle.get('cycle_score')} elapsed={row['elapsed_s']}s", flush=True)
        except Exception as exc:
            row = {
                "id": rid,
                "ok": False,
                "reconstructor": RECON_MODEL,
                "error": str(exc)[:400],
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(f"    → FAIL {row['error'][:100]}", flush=True)
        results.append(row)
        done[rid] = row
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(list(done.values()), f, indent=2)

    ok = [r for r in results if r.get("ok")]
    def mean(key):
        xs = [(r.get("cycle_consistency") or {}).get("cycle_score") for r in ok]
        xs = [x for x in xs if isinstance(x, (int, float))]
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {
        "reconstructor": RECON_MODEL,
        "n_targets": len(ids),
        "n_ok": len(ok),
        "n_fail": sum(1 for r in results if r.get("ok") is False),
        "mean_true_cycle_score": mean("cycle"),
        "note": (
            "True text→diagram cycle with independent reconstructor. "
            "Prior suite 'cycle_consistency' was prediction_fidelity (pred vs gold)."
        ),
    }
    by_band = {}
    for b in ("small", "medium", "large"):
        rs = [r for r in ok if r.get("difficulty") == b]
        xs = [(r.get("cycle_consistency") or {}).get("cycle_score") for r in rs]
        xs = [x for x in xs if isinstance(x, (int, float))]
        by_band[b] = {"n": len(rs), "mean_cycle": round(sum(xs) / len(xs), 4) if xs else None}
    summary["by_difficulty"] = by_band
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {OUT}")


if __name__ == "__main__":
    main()
