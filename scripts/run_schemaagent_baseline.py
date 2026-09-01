#!/usr/bin/env python3
"""
SchemaAgent-style conceptual baseline (Wang et al., arXiv:2503.23886).

Faithful reimplementation of the conceptual path:
  Manager (requirements) → Conceptual Designer → Conceptual Reviewer
stopping before logical/physical DDL. Outputs are adapted into TTD EER IR
and scored with the same node/edge/procedural metrics as Raw/FEV.

Usage::
    cd Research/Codes
    OPENROUTER_PIN_MODEL=1 python3 -u run_schemaagent_baseline.py --limit 54
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.facts import extract_facts, _match_facts
from eer.llm_client import call_llm, extract_json
from eer.pipeline import canonicalize_and_validate
from eer.semantic_match import match_facts_semantic
from eer.usage_meter import aggregate_usage_rows, pop_meter, reset_meter

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"
os.environ.setdefault("OPENROUTER_PIN_MODEL", "1")

RESEARCH = Path(__file__).resolve().parents[1]
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "schemaagent"
STACK = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
)

MANAGER_SYSTEM = """You are the Product Manager agent in a database design team (SchemaAgent).
Analyze the natural-language requirements and produce a concise structured brief:
entities of interest, relationships, constraints, and open questions.
Output JSON only:
{"entities":["..."],"relationships":["..."],"constraints":["..."],"notes":"..."}
"""

CONCEPTUAL_SYSTEM = """You are the Conceptual Designer agent in SchemaAgent.
Given requirements text and a manager brief, produce an Enhanced ER conceptual model
as JSON with this exact schema:
{
  "entities": {
    "EntityName": {
      "attributes": [{"name":"...", "role":"simple|multivalued|derived|composite", "composite_of":[]}],
      "primary_keys": ["..."],
      "weak": false
    }
  },
  "relationships": [
    {
      "name":"...",
      "entities":["A","B"],
      "cardinality":["1","N"],
      "participation":["total","partial"],
      "weak": false,
      "kind":"binary"
    }
  ],
  "isa": [
    {"superclass":"...", "subclasses":["..."], "disjoint":true, "total":false}
  ]
}
Use kind "nary" and >2 entities when needed. Output JSON only.
"""

REVIEWER_SYSTEM = """You are the Conceptual Reviewer agent in SchemaAgent.
Review the conceptual ER JSON against the requirements. Fix missing entities,
wrong cardinalities, weak-entity/ISA errors, and unsupported inventions.
Return the corrected conceptual model in the SAME JSON schema. Output JSON only.
"""


def _compact(obj: Any, limit: int = 6000) -> str:
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + "..."


def conceptual_to_eer_json(conceptual: Dict[str, Any]) -> Dict[str, Any]:
    """Adapt SchemaAgent conceptual JSON into TTD extractor-shaped EER JSON."""
    entities = conceptual.get("entities") or {}
    rels_out: List[Dict[str, Any]] = []
    for rel in conceptual.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        ents = [str(e) for e in (rel.get("entities") or []) if e is not None]
        cards = [str(c) if c is not None else "N" for c in (rel.get("cardinality") or [])]
        parts = [
            str(p) if p is not None else "partial" for p in (rel.get("participation") or [])
        ]
        item = {
            "name": str(rel.get("name") or "Rel"),
            "entities": ents,
            "cardinality": cards,
            "participation": parts,
            "weak": bool(rel.get("weak")),
            "attributes": [
                ({"name": str(a), "role": "simple"} if not isinstance(a, dict) else {
                    "name": str(a.get("name") or "attr"),
                    "role": str(a.get("role") or "simple"),
                    **({"composite_of": a.get("composite_of")} if a.get("composite_of") else {}),
                })
                for a in (rel.get("attributes") or [])
                if a is not None
            ],
        }
        rels_out.append(item)
    for isa in conceptual.get("isa") or []:
        if not isinstance(isa, dict):
            continue
        sc = isa.get("superclass")
        subs = [str(s) for s in (isa.get("subclasses") or []) if s is not None]
        if not sc or not subs:
            continue
        rels_out.append(
            {
                "kind": "isa",
                "name": str(isa.get("rel_name") or "IsA"),
                "superclass": str(sc),
                "subclasses": subs,
                "disjoint": isa.get("disjoint"),
                "total": isa.get("total"),
            }
        )
    # Normalize entity attributes to dict/list forms the canonicalizer accepts
    ents_out: Dict[str, Any] = {}
    if isinstance(entities, dict):
        for name, edata in entities.items():
            if name is None:
                continue
            if not isinstance(edata, dict):
                ents_out[str(name)] = {"attributes": [], "primary_keys": [], "weak": False}
                continue
            attrs = edata.get("attributes") or []
            norm_attrs = []
            for a in attrs:
                if a is None:
                    continue
                if isinstance(a, str):
                    norm_attrs.append({"name": a, "role": "simple"})
                elif isinstance(a, dict):
                    aname = a.get("name")
                    if aname is None:
                        continue
                    norm_attrs.append(
                        {
                            "name": str(aname),
                            "role": str(a.get("role") or "simple"),
                            **(
                                {"composite_of": a.get("composite_of")}
                                if a.get("composite_of")
                                else {}
                            ),
                        }
                    )
            pks = [str(k) for k in (edata.get("primary_keys") or []) if k is not None]
            ents_out[str(name)] = {
                "attributes": norm_attrs,
                "primary_keys": pks,
                "weak": bool(edata.get("weak")),
            }
    return {"entities": ents_out, "relationships": rels_out}


def run_schemaagent(text: str, model: str) -> Dict[str, Any]:
    """Run Manager → Conceptual Designer → Conceptual Reviewer."""
    brief_raw = call_llm(
        [
            {"role": "system", "content": MANAGER_SYSTEM},
            {"role": "user", "content": f"Requirements:\n{text[:4000]}"},
        ],
        model=model,
        task="extractor",
        temperature=0.2,
    )
    try:
        brief = extract_json(brief_raw)
    except Exception:
        brief = {"notes": str(brief_raw)[:1500]}

    conceptual_raw = call_llm(
        [
            {"role": "system", "content": CONCEPTUAL_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Requirements:\n{text[:3500]}\n\nManager brief:\n{_compact(brief, 2500)}\n\n"
                    "Return ONLY the JSON object, no prose."
                ),
            },
        ],
        model=model,
        task="extractor",
        temperature=0.2,
    )
    try:
        conceptual = extract_json(conceptual_raw)
    except Exception:
        # One repair pass if the designer emitted prose around JSON.
        repair = call_llm(
            [
                {
                    "role": "system",
                    "content": "Extract and return ONLY a valid EER conceptual JSON object. No markdown.",
                },
                {"role": "user", "content": conceptual_raw[:12000]},
            ],
            model=model,
            task="extractor",
            temperature=0.0,
        )
        conceptual = extract_json(repair)

    reviewed_raw = call_llm(
        [
            {"role": "system", "content": REVIEWER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Requirements:\n{text[:3000]}\n\nDraft conceptual model:\n"
                    f"{_compact(conceptual, 4500)}\n\n"
                    "Return ONLY the corrected JSON object."
                ),
            },
        ],
        model=model,
        task="extractor",
        temperature=0.1,
    )
    try:
        reviewed = extract_json(reviewed_raw)
    except Exception:
        # Fall back to unreviewed conceptual draft if reviewer JSON is malformed.
        reviewed = conceptual
    eer_json = conceptual_to_eer_json(reviewed)
    pipe = canonicalize_and_validate(eer_json, source_text=text)
    return {
        "brief": brief,
        "conceptual": conceptual,
        "reviewed": reviewed,
        "predicted_json": pipe.canonical_json,
        "graph": pipe.graph,
    }


def score_all(gold, pred_graph) -> Dict[str, float]:
    dec = score_decomposed(pred_graph, gold)
    proc = score_procedural_application(pred_graph, gold)
    g = extract_facts(gold)
    p = extract_facts(pred_graph)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    f1 = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
        "soft_fact_f1": f1,
    }


def _resolve_text(rec, research: Path) -> str:
    for v in ("human", "source", "technical"):
        try:
            t = rec.load_text(variant=v) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    p = research / "Dataset" / "texts" / "human" / "case_studies" / f"{rec.id}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8")
    return ""


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--limit", type=int, default=54)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="schemaagent_cs54")
    args = ap.parse_args()

    ds = UnifiedDataset.load()
    # Prefer same IDs as headline FEV stack
    stack_ids = []
    if (STACK / "per_cell.json").exists():
        stack_ids = [
            r["id"]
            for r in json.loads((STACK / "per_cell.json").read_text(encoding="utf-8"))
            if r.get("ok")
        ]
    records = [r for r in ds.records if r.source == "case_studies"]
    if stack_ids:
        by = {r.id: r for r in records}
        records = [by[i] for i in stack_ids if i in by]
    if args.limit and args.limit > 0:
        records = records[: args.limit]

    out = OUT_ROOT / f"{args.tag}_{args.model.replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {r["id"] for r in per_cell if r.get("ok")}

    # Load FEV/Raw scores for comparison
    fev_by_id = {}
    if (STACK / "per_cell.json").exists():
        for r in json.loads((STACK / "per_cell.json").read_text(encoding="utf-8")):
            if r.get("ok"):
                fev_by_id[r["id"]] = r.get("scores") or {}

    print(f"[schemaagent] n={len(records)} model={args.model}", flush=True)
    for i, rec in enumerate(records, 1):
        if rec.id in done and not args.force:
            print(f"  [{i}/{len(records)}] {rec.id} SKIP", flush=True)
            continue
        text = _resolve_text(rec, RESEARCH)
        if not text.strip():
            print(f"  [{i}] {rec.id} no text", flush=True)
            continue
        try:
            gold = rec.to_graph()
        except Exception as exc:
            print(f"  [{i}] {rec.id} no gold: {exc}", flush=True)
            continue

        print(f"  [{i}/{len(records)}] {rec.id} ...", flush=True)
        reset_meter()
        t0 = time.time()
        row: Dict[str, Any] = {"id": rec.id, "ok": False, "model": args.model}
        try:
            result = run_schemaagent(text, args.model)
            scores = score_all(gold, result["graph"])
            usage = pop_meter()
            fev_scores = fev_by_id.get(rec.id) or {}
            row.update(
                {
                    "ok": True,
                    "scores": {
                        "SchemaAgent": scores,
                        "A": fev_scores.get("A"),
                        "F_Q2": fev_scores.get("F_Q2"),
                    },
                    "usage": usage,
                    "elapsed_s": round(time.time() - t0, 1),
                    "predicted_json": result["predicted_json"],
                    "brief": result["brief"],
                }
            )
            print(
                f"    SA node={scores['node_f1']:.3f} edge={scores['edge_f1']:.3f} "
                f"proc={scores['procedural']:.3f}  "
                f"tok={usage.get('total_tokens')} ${usage.get('cost_usd')}  "
                f"{row['elapsed_s']}s",
                flush=True,
            )
        except Exception as exc:
            pop_meter()
            row["error"] = str(exc)[:500]
            print(f"    FAIL {exc}", flush=True)

        per_cell = [r for r in per_cell if r.get("id") != rec.id]
        slim = {k: v for k, v in row.items() if k not in ("predicted_json", "brief")}
        per_cell.append(slim)
        cells_path.write_text(json.dumps(per_cell, indent=2), encoding="utf-8")
        (out / "cells").mkdir(exist_ok=True)
        (out / "cells" / f"{rec.id}.json").write_text(
            json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    metrics = ["node_f1", "edge_f1", "procedural", "soft_fact_f1"]
    sa_rows = [
        r["scores"]["SchemaAgent"]
        for r in per_cell
        if r.get("ok") and (r.get("scores") or {}).get("SchemaAgent")
    ]
    a_rows = [
        r["scores"]["A"]
        for r in per_cell
        if r.get("ok") and (r.get("scores") or {}).get("A")
    ]
    fev_rows = [
        r["scores"]["F_Q2"]
        for r in per_cell
        if r.get("ok") and (r.get("scores") or {}).get("F_Q2")
    ]
    usage_rows = [r["usage"] for r in per_cell if r.get("ok") and r.get("usage")]
    summary = {
        "model": args.model,
        "n_ok": sum(1 for r in per_cell if r.get("ok")),
        "n_fail": sum(1 for r in per_cell if not r.get("ok")),
        "means": {
            "SchemaAgent": mean_of(sa_rows, metrics),
            "A": mean_of(a_rows, metrics),
            "F_Q2": mean_of(fev_rows, metrics),
        },
        "usage": aggregate_usage_rows(usage_rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    m = summary["means"]
    u = summary["usage"]
    lines = [
        f"# SchemaAgent baseline (`{args.tag}`)",
        "",
        f"Model: `{args.model}`  n_ok={summary['n_ok']} fail={summary['n_fail']}",
        "",
        "| Method | Node | Edge | Proc | Soft F1 |",
        "|--------|-----:|-----:|-----:|--------:|",
        f"| Raw (A) | {m['A'].get('node_f1',0):.3f} | {m['A'].get('edge_f1',0):.3f} | {m['A'].get('procedural',0):.3f} | {m['A'].get('soft_fact_f1',0):.3f} |",
        f"| SchemaAgent | {m['SchemaAgent'].get('node_f1',0):.3f} | {m['SchemaAgent'].get('edge_f1',0):.3f} | {m['SchemaAgent'].get('procedural',0):.3f} | {m['SchemaAgent'].get('soft_fact_f1',0):.3f} |",
        f"| FEV | {m['F_Q2'].get('node_f1',0):.3f} | {m['F_Q2'].get('edge_f1',0):.3f} | {m['F_Q2'].get('procedural',0):.3f} | {m['F_Q2'].get('soft_fact_f1',0):.3f} |",
        "",
        f"SchemaAgent usage (sum over ok): prompt={u.get('prompt_tokens')} "
        f"completion={u.get('completion_tokens')} time={u.get('latency_s')}s "
        f"cost=${u.get('cost_usd')}  "
        f"(mean tok_in={u.get('mean_prompt_tokens')} tok_out={u.get('mean_completion_tokens')} "
        f"time={u.get('mean_latency_s')}s cost=${u.get('mean_cost_usd')})",
        "",
        "SchemaAgent here is the published conceptual Manager→Designer→Reviewer path",
        "(Wang et al., 2025); logical/physical DDL stages are omitted for EER scoring.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
