#!/usr/bin/env python3
"""
Wait for case-study extracts to finish, then eval, charts, and report refresh artifacts.

Does not edit the paper/report prose itself; writes:
  - eval summaries for free/qwen when pipes complete
  - Q2 summary JSON for Gemini/GPT
  - Reports/CASE_STUDIES_EXPERIMENTS.md
  - regenerated charts via export_case_studies_charts.py
  - Reports/case_studies_final_numbers.json (for report/paper edits)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CODES = Path(__file__).resolve().parent
RESEARCH = CODES.parent
ROOT = RESEARCH.parent
PIPE = RESEARCH / "Experiments" / "text-to-eerd"
SCALE = RESEARCH / "Experiments" / "eval_methods" / "scale_up"
META = RESEARCH / "Experiments" / "eval_methods" / "case_studies_experiments"
PY = sys.executable

MODELS = {
    "free": "openai_gpt-oss-20b-free",
    "llama": "meta-llama_llama-3.1-8b-instruct",
    "gemini": "google_gemini-3-flash-preview",
    "qwen": "qwen_qwen3.7-plus",
    "gpt": "openai_gpt-5.3-chat",
}


def pipe_count(slug: str) -> int:
    d = PIPE / slug / "case_studies_54"
    if not d.exists():
        return 0
    return sum(1 for _ in d.glob("*/pipeline.json"))


def eval_summary(slug: str):
    sp = SCALE / f"{slug}_case_studies_54" / "summary.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def q2_summary(slug: str):
    root = RESEARCH / "Experiments" / "eval_methods" / "q2_verify_refine" / slug / "case_studies_54"
    pr = root / "per_record.json"
    if not pr.exists():
        return None
    rows = json.loads(pr.read_text())
    if not rows:
        return None
    import statistics as st

    def mean_path(a, b):
        return st.mean(r[a][b] for r in rows)

    dp = [r["delta_procedural"] for r in rows]
    dn = [r["delta_node_f1"] for r in rows]

    def usd(xs):
        u = sum(1 for d in xs if d > 1e-9)
        d = sum(1 for d in xs if d < -1e-9)
        return [u, len(xs) - u - d, d]

    summary = {
        "n": len(rows),
        "means": {
            "baseline_procedural": round(mean_path("baseline", "procedural"), 4),
            "refined_procedural": round(mean_path("refined", "procedural"), 4),
            "delta_procedural": round(st.mean(dp), 4),
            "baseline_node_f1": round(mean_path("baseline", "node_f1"), 4),
            "refined_node_f1": round(mean_path("refined", "node_f1"), 4),
            "delta_node_f1": round(st.mean(dn), 4),
            "baseline_edge_f1": round(mean_path("baseline", "edge_f1"), 4),
            "refined_edge_f1": round(mean_path("refined", "edge_f1"), 4),
        },
        "procedural_up_same_down": usd(dp),
        "node_up_same_down": usd(dn),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_eval(key: str) -> None:
    print(f"[eval] {key}", flush=True)
    subprocess.run(
        [PY, "-u", "run_case_studies_experiments.py", "--phase", "eval", "--models", key],
        cwd=str(CODES),
        check=False,
    )


def metric(s, meth, key):
    m = (s.get("methods") or {}).get(meth) or {}
    return ((m.get("means") or {}).get(key))


def write_live_md(rows, q2g, q2p) -> None:
    lines = [
        "# Case studies experiments (real-world published texts)",
        "",
        f"Updated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Extract/eval suite on **54** verbatim university/textbook case studies (`case_studies_54`).",
        "Full write-up: [`Complete Report.md`](Complete%20Report.md) §5.24 · charts: [`CASE_STUDIES_CHARTS.pdf`](CASE_STUDIES_CHARTS.pdf).",
        "",
        "| Model | Pipes | Eval n | Node F1 | Edge F1 | Procedural | Query support | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['n_pipes']} | {r.get('n_eval') or '—'} | "
            f"{r.get('node_f1') if r.get('node_f1') is not None else '—'} | "
            f"{r.get('edge_f1') if r.get('edge_f1') is not None else '—'} | "
            f"{r.get('procedural') if r.get('procedural') is not None else '—'} | "
            f"{r.get('query_support') if r.get('query_support') is not None else '—'} | "
            f"{r['status']} |"
        )
    lines += ["", "## Q2 verify-then-refine", ""]
    for name, q in [("Gemini", q2g), ("GPT-5.3", q2p)]:
        if not q:
            lines.append(f"- {name}: incomplete")
            continue
        m = q["means"]
        usd = q["procedural_up_same_down"]
        lines.append(
            f"- **{name}** n={q['n']}: procedural {m['baseline_procedural']:.3f}→{m['refined_procedural']:.3f} "
            f"(Δ {m['delta_procedural']:+.3f}); node {m['baseline_node_f1']:.3f}→{m['refined_node_f1']:.3f} "
            f"(Δ {m['delta_node_f1']:+.3f}); proc up/same/down {usd[0]}/{usd[1]}/{usd[2]}"
        )
    out = ROOT / "Reports" / "CASE_STUDIES_EXPERIMENTS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"[ok] {out}")


def collect() -> dict:
    rows = []
    for key, slug in MODELS.items():
        n_pipe = pipe_count(slug)
        s = eval_summary(slug)
        if s:
            rows.append(
                {
                    "model": key,
                    "n_pipes": n_pipe,
                    "n_eval": s.get("n_evaluated"),
                    "node_f1": metric(s, "decomposed_scoring", "node_f1"),
                    "edge_f1": metric(s, "decomposed_scoring", "edge_f1"),
                    "procedural": metric(s, "declarative_procedural", "procedural.procedural_accuracy"),
                    "query_support": metric(s, "downstream_queries", "query_support_rate"),
                    "status": "eval_done",
                }
            )
        else:
            rows.append(
                {
                    "model": key,
                    "n_pipes": n_pipe,
                    "status": "extracting" if n_pipe < 54 else "awaiting_eval",
                }
            )
    q2g = q2_summary(MODELS["gemini"])
    q2p = q2_summary(MODELS["gpt"])
    return {"rows": rows, "q2_gemini": q2g, "q2_gpt": q2p}


def main() -> None:
    deadline = time.time() + 4 * 3600
    evaluated = set()
    while time.time() < deadline:
        for key, slug in MODELS.items():
            if key in evaluated:
                continue
            if pipe_count(slug) >= 54 and eval_summary(slug) is None:
                run_eval(key)
                evaluated.add(key)
            elif eval_summary(slug) is not None:
                evaluated.add(key)

        data = collect()
        write_live_md(data["rows"], data["q2_gemini"], data["q2_gpt"])
        META.mkdir(parents=True, exist_ok=True)
        (META / "interim_results.json").write_text(json.dumps(data["rows"], indent=2) + "\n")

        done_extract = all(pipe_count(s) >= 54 for s in MODELS.values())
        done_eval = all(eval_summary(s) is not None for s in MODELS.values())
        done_q2 = (
            data["q2_gemini"]
            and data["q2_gemini"]["n"] >= 54
            and data["q2_gpt"]
            and data["q2_gpt"]["n"] >= 54
        )
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] extract={done_extract} "
            f"eval={done_eval} q2={done_q2} pipes="
            + ",".join(f"{k}:{pipe_count(s)}" for k, s in MODELS.items()),
            flush=True,
        )
        if done_extract and done_eval and done_q2:
            break
        time.sleep(45)

    data = collect()
    write_live_md(data["rows"], data["q2_gemini"], data["q2_gpt"])
    nums = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "extract": data["rows"],
        "q2_gemini": data["q2_gemini"],
        "q2_gpt": data["q2_gpt"],
        "text_metrics": json.loads(
            (
                RESEARCH
                / "Experiments"
                / "eval_methods"
                / "case_studies_text_metrics"
                / "summary.json"
            ).read_text()
        ),
    }
    # full corpus compare
    full = {}
    for slug, name in [
        ("google_gemini-3-flash-preview_326", "gemini"),
        ("openai_gpt-5.3-chat_326", "gpt"),
    ]:
        sp = SCALE / slug / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            full[name] = {
                "node_f1": metric(s, "decomposed_scoring", "node_f1"),
                "edge_f1": metric(s, "decomposed_scoring", "edge_f1"),
                "procedural": metric(s, "declarative_procedural", "procedural.procedural_accuracy"),
                "n": s.get("n_evaluated"),
            }
    nums["full_corpus"] = full
    outj = ROOT / "Reports" / "case_studies_final_numbers.json"
    outj.write_text(json.dumps(nums, indent=2) + "\n")
    print(f"[ok] {outj}")

    subprocess.run([PY, "-u", "export_case_studies_charts.py"], cwd=str(CODES), check=False)
    print("FINALIZE_DONE", flush=True)


if __name__ == "__main__":
    main()
