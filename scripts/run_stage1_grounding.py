#!/usr/bin/env python3
"""
Stage-1 inventory grounding / hallucination rate.

Scores every inventory atom against the published source text:

  * heuristic: normalized token / phrase presence in the narrative
  * optional LLM judge: GROUNDED vs HALLUCINATED (open-weight only)

A 50–100 inventory subsample is enough for the paper; default is all
published-pin inventories on disk (Llama / Qwen / Gemma).

Usage::

    # heuristic only (CPU, seconds)
    python3 -u run_stage1_grounding.py --no-llm

    # heuristic + LLM judge on a 100-inventory sample
    LLM_BACKEND=ollama OLLAMA_HOST=http://127.0.0.1:11453 \\
      python3 -u run_stage1_grounding.py --model qwen3.5:35b --limit-inventories 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.fact_preserving_pipeline import _inventory_atoms
from eer.llm_client import call_llm

load_dotenv()

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "stage1_grounding"

STACKS = {
    "Qwen": "stack_f_q2_goldfree_ollama_qwen3.5_35b",
    "Llama": "stack_f_q2_goldfree_ollama_llama3.1_8b",
    "Gemma": "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
}

JUDGE_SYSTEM = (
    "You are auditing a fact inventory extracted from requirements text. "
    "Decide whether ONE atom is supported by the text (explicitly stated or "
    "strongly implied) or invented. Reply with a single word: GROUNDED or HALLUCINATED."
)
JUDGE_USER = """Requirements text:
{text}

Inventory atom: {atom}

Is this atom source-grounded or hallucinated?
Answer GROUNDED or HALLUCINATED only."""


def resolve_stack_dir(prefix: str) -> Optional[Path]:
    """Find a stack directory, including Exxact ``{prefix}_{model}`` names."""
    exact = PILOT / prefix
    if (exact / "cells").is_dir():
        return exact
    matches = sorted(p for p in PILOT.glob(prefix + "*") if (p / "cells").is_dir())
    return matches[0] if matches else None


def resolve_text(rec) -> str:
    """Load published narrative text with filesystem fallbacks."""
    for variant in ("human", "source", "technical"):
        try:
            text = rec.load_text(variant=variant) or ""
        except Exception:
            text = ""
        if text.strip():
            return text
    rid = rec.id
    for channel in ("human", "source", "technical"):
        p = RESEARCH / "Dataset" / "texts" / channel / "case_studies" / f"{rid}.txt"
        if p.exists():
            t = p.read_text(encoding="utf-8")
            if t.strip():
                return t
    return ""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def heuristic_grounded(atom: str, text: str) -> Tuple[bool, str]:
    """
    Return (grounded, reason) using normalized substring overlap.

    Entity / attribute / key / relationship name tokens must appear in the
    source. Cardinality and participation atoms are grounded if the parent
    relationship name appears and the text uses one/many language.
    """
    blob = text.lower()
    compact = _norm(text)
    kind, _, rest = atom.partition(":")
    tokens: List[str] = []
    if kind == "entity":
        tokens = [rest]
    elif kind in ("attr", "key"):
        ent, _, name = rest.partition(".")
        tokens = [name or rest, ent]
    elif kind in ("rel", "card", "part", "weak_rel"):
        tokens = [rest.split(":")[0]]
        tokens.extend(rest.replace(":", "/").split("/"))
    elif kind == "weak":
        tokens = [rest]
    elif kind == "isa":
        tokens = re.split(r"[->,/]", rest)
    else:
        tokens = [rest]

    hits = []
    for tok in tokens:
        t = tok.strip()
        if len(t) < 2:
            continue
        if t.lower() in blob or _norm(t) in compact:
            hits.append(t)
    if kind in ("card", "part"):
        has_card = any(
            w in blob
            for w in ("many", "one", "exactly", "at least", "several", "multiple")
        )
        if hits and has_card:
            return True, "rel+cardinality-language"
        if hits:
            return True, "rel-name-only"
        return False, "no-rel-or-card"
    if hits:
        return True, f"token-hit:{hits[0]}"
    return False, "no-token"


def llm_judge(text: str, atom: str, model: str) -> str:
    """Ask the local model to label one atom GROUNDED or HALLUCINATED."""
    raw = call_llm(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": JUDGE_USER.format(text=text[:3500], atom=atom),
            },
        ],
        model=model,
        task="text_generation",
        temperature=0.0,
    )
    ans = (raw or "").strip().upper()
    if "HALLUCINATED" in ans:
        return "HALLUCINATED"
    if "GROUNDED" in ans:
        return "GROUNDED"
    return "UNKNOWN"


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_inventories(limit_per_model: int) -> List[Dict[str, Any]]:
    """Load inventories from gold-free stack cells."""
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    rows: List[Dict[str, Any]] = []
    for name, prefix in STACKS.items():
        stack = resolve_stack_dir(prefix)
        if stack is None:
            print(f"[skip] {name}: no cells", flush=True)
            continue
        cells = sorted((stack / "cells").glob("*.json"))
        kept = 0
        for path in cells:
            cell = json.loads(path.read_text(encoding="utf-8"))
            if not cell.get("ok"):
                continue
            inv = cell.get("inventory") or cell.get("audited_inventory") or {}
            if not isinstance(inv, dict) or not inv:
                continue
            rec = by_id.get(cell["id"])
            if rec is None:
                continue
            text = resolve_text(rec)
            if not text.strip():
                continue
            rows.append(
                {
                    "id": cell["id"],
                    "model": name,
                    "stack": stack.name,
                    "text": text,
                    "inventory": inv,
                    "atoms": _inventory_atoms(inv),
                }
            )
            kept += 1
            if limit_per_model and kept >= limit_per_model:
                break
        print(f"[load] {name} inventories={kept} from {stack.name}", flush=True)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate heuristic (and LLM) grounding rates per backbone."""
    by_model: Dict[str, Any] = {}
    for name in STACKS:
        mine = [r for r in rows if r["model"] == name]
        if not mine:
            continue
        n_atoms = sum(len(r["atoms"]) for r in mine)
        n_h = sum(r["heuristic"]["n_grounded"] for r in mine)
        n_llm = sum(r.get("llm", {}).get("n_judged", 0) for r in mine)
        n_llm_g = sum(r.get("llm", {}).get("n_grounded", 0) for r in mine)
        by_kind: Dict[str, List[int]] = {}
        for r in mine:
            for atom, hit in zip(r["atoms"], r["heuristic"]["labels"]):
                kind = atom.split(":", 1)[0]
                by_kind.setdefault(kind, [0, 0])
                by_kind[kind][1] += 1
                if hit:
                    by_kind[kind][0] += 1
        by_model[name] = {
            "n_inventories": len(mine),
            "n_atoms": n_atoms,
            "heuristic_grounded": n_h,
            "heuristic_rate": round(n_h / n_atoms, 4) if n_atoms else 0.0,
            "heuristic_hallucination_rate": round(1.0 - (n_h / n_atoms), 4)
            if n_atoms
            else 0.0,
            "llm_n_judged": n_llm,
            "llm_grounded": n_llm_g,
            "llm_rate": round(n_llm_g / n_llm, 4) if n_llm else None,
            "by_kind": {
                k: {"grounded": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)}
                for k, v in by_kind.items()
            },
        }
    return by_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="", help="Ollama judge model (optional)")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--limit-inventories", type=int, default=0, help="Per backbone")
    ap.add_argument("--max-llm-atoms", type=int, default=0, help="0 = all heuristic atoms")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    use_llm = bool(args.model) and not args.no_llm

    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = OUT / "per_inventory.json"
    rows: List[Dict[str, Any]] = []
    if rows_path.exists() and not args.force:
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
    done = {
        (r["model"], r["id"])
        for r in rows
        if r.get("heuristic") and (not use_llm or r.get("llm"))
    }

    inventories = collect_inventories(args.limit_inventories)
    print(
        f"[ground] n={len(inventories)} llm={use_llm} model={args.model} "
        f"host={os.environ.get('OLLAMA_HOST')}",
        flush=True,
    )

    llm_budget = args.max_llm_atoms
    judged = 0
    for i, inv_row in enumerate(inventories, 1):
        key = (inv_row["model"], inv_row["id"])
        if key in done and not args.force:
            print(f"  [{i}/{len(inventories)}] {inv_row['model']} {inv_row['id']} SKIP", flush=True)
            continue
        t0 = time.time()
        labels = []
        reasons = []
        for atom in inv_row["atoms"]:
            hit, why = heuristic_grounded(atom, inv_row["text"])
            labels.append(hit)
            reasons.append(why)
        rec: Dict[str, Any] = {
            "id": inv_row["id"],
            "model": inv_row["model"],
            "stack": inv_row["stack"],
            "atoms": inv_row["atoms"],
            "heuristic": {
                "labels": labels,
                "reasons": reasons,
                "n_atoms": len(inv_row["atoms"]),
                "n_grounded": sum(1 for x in labels if x),
            },
        }
        if use_llm:
            llm_labels = []
            for atom in inv_row["atoms"]:
                if llm_budget and judged >= llm_budget:
                    break
                lab = llm_judge(inv_row["text"], atom, args.model)
                llm_labels.append({"atom": atom, "label": lab})
                judged += 1
            rec["llm"] = {
                "n_judged": len(llm_labels),
                "n_grounded": sum(1 for x in llm_labels if x["label"] == "GROUNDED"),
                "n_hallucinated": sum(
                    1 for x in llm_labels if x["label"] == "HALLUCINATED"
                ),
                "labels": llm_labels,
            }
        rec["elapsed_s"] = round(time.time() - t0, 1)
        rows = [r for r in rows if not (r.get("model") == rec["model"] and r.get("id") == rec["id"])]
        rows.append(rec)
        dump_json(rows_path, rows)
        h = rec["heuristic"]
        extra = ""
        if rec.get("llm"):
            extra = (
                f" llm={rec['llm']['n_grounded']}/{rec['llm']['n_judged']}"
            )
        print(
            f"  [{i}/{len(inventories)}] {rec['model']} {rec['id']} "
            f"heur={h['n_grounded']}/{h['n_atoms']}{extra} {rec['elapsed_s']}s",
            flush=True,
        )

    by_model = summarize(rows)
    payload = {
        "n_inventories": len(rows),
        "llm_model": args.model if use_llm else None,
        "by_model": by_model,
    }
    dump_json(OUT / "summary.json", payload)
    lines = [
        "# Stage-1 inventory grounding",
        "",
        f"Inventories: {len(rows)}   LLM judge: {args.model if use_llm else 'off'}",
        "",
        "| Model | n inv | n atoms | Heur. grounded | Heur. hallu. | LLM grounded |",
        "|-------|------:|--------:|---------------:|-------------:|-------------:|",
    ]
    for name, block in by_model.items():
        llm = f"{block['llm_rate']:.3f}" if block["llm_rate"] is not None else "—"
        lines.append(
            f"| {name} | {block['n_inventories']} | {block['n_atoms']} | "
            f"{block['heuristic_rate']:.3f} | {block['heuristic_hallucination_rate']:.3f} | "
            f"{llm} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
