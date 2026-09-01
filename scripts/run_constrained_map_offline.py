#!/usr/bin/env python3
"""
Post-hoc constrained MAP over cached SC@3 (and A vs F) candidates.

No extra generation: select argmax log P(T|G)+log P(G) among WF(G) candidates.
Fits a cheap structural prior on books+internet gold graphs.

Usage::
    cd Research/Codes
    python3 -u run_constrained_map_offline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.constrained_decode import map_decode
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.decomposed import score_decomposed
from eer.ir import from_dict, to_dict
from eer.pipeline import canonicalize_and_validate
from eer.prior import SchemaPrior

RESEARCH = Path(__file__).resolve().parents[1]
SC_DIR = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "self_consistency_cs54"
SCALE = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "scale_afgi_cs_layman_openai_gpt-5.3-chat"
    / "cells"
    / "human_case_studies"
)
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "constrained_map"


def score_graph(gold, pred) -> Dict[str, float]:
    dec = score_decomposed(pred, gold)
    proc = score_procedural_application(pred, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def resolve_text(rec, research: Path) -> str:
    for variant in ("human", "source", "technical"):
        try:
            t = rec.load_text(variant=variant) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    rid = rec.id
    for channel in ("human", "source", "technical"):
        p = research / "Dataset" / "texts" / channel / "case_studies" / f"{rid}.txt"
        if p.exists():
            t = p.read_text(encoding="utf-8")
            if t.strip():
                return t
    return ""


def load_sample_jsons(rid: str) -> List[Dict[str, Any]]:
    rec_dir = SC_DIR / "cells" / rid
    out: List[Dict[str, Any]] = []
    if not rec_dir.exists():
        return out
    for s in range(8):
        p = rec_dir / f"sample_{s}.json"
        if not p.exists():
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        g = blob.get("graph") or blob.get("predicted_json") or blob
        if isinstance(g, dict) and (g.get("entities") or g.get("relationships")):
            out.append(g)
    return out


def main() -> None:
    ds = UnifiedDataset.load()
    prior_graphs = []
    for rec in ds.with_gold():
        if rec.source in ("books", "internet"):
            try:
                prior_graphs.append(rec.to_graph())
            except Exception:
                continue
    prior = SchemaPrior().fit(prior_graphs)

    sc_index = json.loads((SC_DIR / "per_cell.json").read_text(encoding="utf-8"))
    ok_ids = [r["id"] for r in sc_index if r.get("ok")]
    by_id = {r.id: r for r in ds.records}

    per_cell: List[Dict[str, Any]] = []
    for rid in ok_ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        gold = rec.to_graph()
        text = resolve_text(rec, RESEARCH)
        cands = load_sample_jsons(rid)
        a_cell = SCALE / rid / "A_raw.json"
        f_cell = SCALE / rid / "F_fact_direct.json"
        extra: List[Dict[str, Any]] = []
        for p in (a_cell, f_cell):
            if p.exists():
                blob = json.loads(p.read_text(encoding="utf-8"))
                pj = blob.get("predicted_json")
                if isinstance(pj, dict):
                    extra.append(pj)
        # Primary: SC samples. Secondary: A vs F if SC missing.
        use = cands if cands else extra
        if not use:
            continue
        result = map_decode(use, text, prior=prior, require_wf=True)
        if result is None:
            continue
        scores = score_graph(gold, result.graph)
        vote_scores = None
        vote_path = SC_DIR / "cells" / rid / "vote.json"
        if vote_path.exists():
            vote_blob = json.loads(vote_path.read_text(encoding="utf-8"))
            vg = vote_blob.get("graph")
            if vg:
                vote_scores = score_graph(gold, from_dict(vg))
        per_cell.append(
            {
                "id": rid,
                "ok": True,
                "n_candidates": len(use),
                "source": "sc" if cands else "af",
                "wf_satisfied": result.wf_satisfied,
                "map_score": result.map_score,
                "map": scores,
                "sc_vote": vote_scores,
            }
        )

    metrics = ["node_f1", "edge_f1", "procedural"]
    map_rows = [r["map"] for r in per_cell]
    vote_rows = [r["sc_vote"] for r in per_cell if r.get("sc_vote")]
    summary = {
        "n": len(per_cell),
        "n_prior_graphs": len(prior_graphs),
        "map": mean_of(map_rows, metrics),
        "sc_vote": mean_of(vote_rows, metrics) if vote_rows else {},
        "n_wf": sum(1 for r in per_cell if r.get("wf_satisfied")),
        "note": "Post-hoc MAP over cached candidates; no extra LLM generation.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_cell.json").write_text(json.dumps(per_cell, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Post-hoc constrained MAP",
        "",
        f"n={summary['n']} (SC samples when present; else A vs F)",
        f"prior fit on {summary['n_prior_graphs']} books+internet gold graphs",
        f"WF(G) satisfied: {summary['n_wf']}/{summary['n']}",
        "",
        f"- MAP node/edge/proc: {summary['map'].get('node_f1')} / "
        f"{summary['map'].get('edge_f1')} / {summary['map'].get('procedural')}",
    ]
    if summary.get("sc_vote"):
        lines.append(
            f"- SC@3 vote (same n subset): {summary['sc_vote'].get('node_f1')} / "
            f"{summary['sc_vote'].get('edge_f1')} / {summary['sc_vote'].get('procedural')}"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
