#!/usr/bin/env python3
"""
Download case-study sources, score published texts with dual-channel metrics,
and compare against existing technical vs layman (human) aggregates.

Usage::
    cd Research/Codes
    python3 compare_case_studies_text_metrics.py
    python3 compare_case_studies_text_metrics.py --skip-download
    python3 compare_case_studies_text_metrics.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from eer import UnifiedDataset
from run_dual_text_metrics import aggregate, score_channel

RESEARCH = Path(__file__).resolve().parents[1]
DS = RESEARCH / "Dataset"
MANIFEST = DS / "case_studies" / "manifest.json"
DOWNLOAD_DIR = DS / "case_studies" / "downloads"
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "case_studies_text_metrics"
DUAL_V2 = RESEARCH / "Experiments" / "eval_methods" / "dual_channel_text_metrics_v2"
REPORT = RESEARCH.parent / "Reports" / "CASE_STUDIES_TEXT_METRICS.md"

# Baseline sources for technical vs layman comparison (synthetic-on-real-graph).
BASELINE_SOURCES = ("books", "internet")


def _mean(xs: List[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


def _safe_name(url: str) -> str:
    """Build a filesystem-safe filename from a URL."""
    p = urlparse(url)
    host = (p.netloc or "unknown").replace(".", "_")
    path = (p.path or "/index").rstrip("/")
    leaf = path.split("/")[-1] or "index"
    leaf = re.sub(r"[^a-zA-Z0-9._-]+", "_", leaf)[:80]
    if not Path(leaf).suffix:
        leaf += ".html"
    return f"{host}__{leaf}"


def download_sources(urls: List[str]) -> Dict[str, Any]:
    """Download every unique case-study source URL into downloads/."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    log: Dict[str, Any] = {"n_urls": len(urls), "ok": [], "fail": []}
    for url in urls:
        name = _safe_name(url)
        dest = DOWNLOAD_DIR / name
        meta = DOWNLOAD_DIR / f"{name}.meta.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TTD research)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "")
            dest.write_bytes(data)
            meta.write_text(
                json.dumps(
                    {
                        "url": url,
                        "path": str(dest.relative_to(DS.parent)),
                        "bytes": len(data),
                        "content_type": ctype,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            log["ok"].append({"url": url, "file": name, "bytes": len(data)})
            print(f"[dl ok] {len(data):7d}  {url}", flush=True)
        except Exception as exc:
            log["fail"].append({"url": url, "error": str(exc)})
            print(f"[dl FAIL] {url}  ({exc})", flush=True)
    (DOWNLOAD_DIR / "download_log.json").write_text(json.dumps(log, indent=2) + "\n")
    return log


def load_baseline_rows() -> Dict[str, List[dict]]:
    """Load prior dual-metrics rows for books+internet technical/human."""
    out = {"technical": [], "human": []}
    for src in BASELINE_SOURCES:
        for channel in ("technical", "human"):
            path = DUAL_V2 / f"per_record_{src}_{channel}.json"
            if not path.exists():
                print(f"[warn] missing baseline {path}", flush=True)
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            out[channel].extend(rows)
    return out


def score_case_studies(limit: int = 0) -> List[dict]:
    """Score each case_studies published text once against its gold graph."""
    ds = UnifiedDataset.load()
    recs = [r for r in ds.records if r.source == "case_studies"]
    recs.sort(key=lambda r: r.id)
    if limit:
        recs = recs[:limit]

    rows: List[dict] = []
    print(f"[*] scoring case_studies n={len(recs)}", flush=True)
    t0 = time.time()
    for i, rec in enumerate(recs, 1):
        # Prefer story path if present; else technical (== published verbatim).
        text = rec.load_text(variant="human") or rec.load_text(variant="technical") or ""
        if not text.strip():
            print(f"[{i}/{len(recs)}] SKIP empty {rec.id}", flush=True)
            continue
        try:
            gold = rec.to_graph()
        except Exception as exc:
            print(f"[{i}/{len(recs)}] FAIL graph {rec.id}: {exc}", flush=True)
            continue
        print(f"[{i}/{len(recs)}] {rec.id}", flush=True)
        scored = score_channel(gold, text)
        rows.append({"id": rec.id, "source": "case_studies", "channel": "published", **scored})
    print(f"[*] scored {len(rows)} in {time.time() - t0:.1f}s", flush=True)
    return rows


def metric_table(
    tech: Dict[str, Any],
    human: Dict[str, Any],
    published: Dict[str, Any],
) -> str:
    """Markdown table: Metric | Technical | Layman | Case studies | Δ vs tech | Δ vs layman."""
    keys = [
        ("n", "n"),
        ("n_words", "n_words"),
        ("core_triple_recall_literal", "core_triple_recall_literal"),
        ("core_triple_recall_soft", "core_triple_recall_soft"),
        ("nli_coverage", "nli_coverage"),
        ("under_description", "under_description"),
        ("quantity_score", "quantity_score"),
        ("explicitness_rate", "explicitness_rate"),
        ("lexical_distance", "lexical_distance"),
        ("noise_level", "noise_level"),
    ]

    def val(blob: Dict[str, Any], key: str) -> Optional[float]:
        if key == "n":
            return float(blob.get("n") or 0)
        cell = blob.get(key)
        if isinstance(cell, dict):
            return cell.get("mean")
        return None

    lines = [
        "| Metric | Technical (books+internet) | Layman (books+internet) | Case studies (published) | Δ vs tech | Δ vs layman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in keys:
        t = val(tech, key)
        h = val(human, key)
        p = val(published, key)
        d_t = None if t is None or p is None or key == "n" else round(p - t, 4)
        d_h = None if h is None or p is None or key == "n" else round(p - h, 4)

        def fmt(x: Optional[float]) -> str:
            if x is None:
                return "—"
            if key == "n":
                return str(int(x))
            return f"{x:.4f}"

        lines.append(
            f"| {label} | {fmt(t)} | {fmt(h)} | {fmt(p)} | {fmt(d_t)} | {fmt(d_h)} |"
        )
    return "\n".join(lines)


def write_report(
    summary: Dict[str, Any],
    download_log: Optional[Dict[str, Any]],
) -> None:
    """Write markdown comparison report."""
    tech = summary["baseline"]["technical"]
    human = summary["baseline"]["human"]
    pub = summary["case_studies"]["published"]
    dl_note = ""
    if download_log:
        dl_note = (
            f"- Source downloads: **{len(download_log.get('ok', []))}** ok / "
            f"**{len(download_log.get('fail', []))}** failed "
            f"(see `Dataset/case_studies/downloads/download_log.json`)\n"
        )
    body = f"""# Case studies text metrics vs technical & layman

Published real-world requirement texts (`case_studies`) scored with the same
offline dual-channel suite used for technical vs human texts
(`run_dual_text_metrics.py` / `score_channel`).

Baseline technical & layman numbers are pooled from existing
`dual_channel_text_metrics_v2` per-record files for **books + internet**
(synthetic-on-real-graph technical briefs vs layperson paraphrases).

{dl_note}- Case studies scored: **{pub.get('n', 0)}**
- Artifacts: `Research/Experiments/eval_methods/case_studies_text_metrics/`

## Aggregate comparison

{metric_table(tech, human, pub)}

## Notes

- Case-study texts are **verbatim published** narratives (not LLM-generated).
  For these records, technical/human on-disk files currently hold the same
  published text; metrics above use that published channel once.
- Soft triple recall near technical / above layman means the published wording
  still covers gold facts under soft matching; literal recall and explicitness
  show how schema-like the wording is vs project briefs / lay paraphrases.
- Negative Δ vs tech on explicitness / literal recall is expected for textbook
  prose and tutorial entity descriptions that are less label-explicit than
  generated technical briefs.

## Per-source baseline (reference)

Books/internet means are also kept separately in
`dual_channel_text_metrics_v2/summary.json`.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(body + "\n", encoding="utf-8")
    print(f"[ok] report → {REPORT}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    urls = sorted({c["source_url"] for c in manifest["cases"]})

    download_log = None
    if not args.skip_download:
        print(f"[*] downloading {len(urls)} unique sources → {DOWNLOAD_DIR}", flush=True)
        download_log = download_sources(urls)
    else:
        log_path = DOWNLOAD_DIR / "download_log.json"
        if log_path.exists():
            download_log = json.loads(log_path.read_text(encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    case_rows = score_case_studies(limit=args.limit)
    (OUT_DIR / "per_record_case_studies_published.json").write_text(
        json.dumps(case_rows, indent=2) + "\n", encoding="utf-8"
    )

    baseline = load_baseline_rows()
    summary = {
        "baseline_sources": list(BASELINE_SOURCES),
        "baseline": {
            "technical": aggregate(baseline["technical"]),
            "human": aggregate(baseline["human"]),
        },
        "case_studies": {
            "published": aggregate(case_rows),
        },
        "download": {
            "n_ok": len((download_log or {}).get("ok", [])),
            "n_fail": len((download_log or {}).get("fail", [])),
        },
    }
    # Deltas for machine use
    def mean_of(blob: Dict[str, Any], key: str) -> Optional[float]:
        cell = blob.get(key)
        return cell.get("mean") if isinstance(cell, dict) else None

    pub = summary["case_studies"]["published"]
    tech = summary["baseline"]["technical"]
    human = summary["baseline"]["human"]
    deltas = {}
    for key in (
        "n_words",
        "core_triple_recall_literal",
        "core_triple_recall_soft",
        "explicitness_rate",
        "lexical_distance",
        "noise_level",
        "under_description",
        "quantity_score",
    ):
        p, t, h = mean_of(pub, key), mean_of(tech, key), mean_of(human, key)
        deltas[key] = {
            "vs_technical": None if p is None or t is None else round(p - t, 4),
            "vs_layman": None if p is None or h is None else round(p - h, 4),
        }
    summary["deltas_published"] = deltas

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(summary, download_log)
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {OUT_DIR}")


if __name__ == "__main__":
    main()
