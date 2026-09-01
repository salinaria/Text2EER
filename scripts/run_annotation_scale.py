#!/usr/bin/env python3
"""
Annotation-scale experiment: extract + semantic fact-verification pack.

Corpus (seed 42):
  - all books
  - half of internet
  - 1/4 of generated_hard

Usage::
    python3 run_annotation_scale.py --phase extract_hard
    python3 run_annotation_scale.py --phase build_pack
    python3 run_annotation_scale.py --phase sync_annotation
    python3 run_annotation_scale.py --phase all
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from eer import UnifiedDataset
from eer.env_loader import load_dotenv

load_dotenv()

RESEARCH = Path(__file__).resolve().parents[1]
CODES = Path(__file__).resolve().parent
SCALE = RESEARCH / "Experiments" / "eval_methods" / "validation" / "annotation_scale"
IDS_PATH = SCALE / "sample_ids.json"
HARD_PIPE = (
    RESEARCH
    / "Experiments"
    / "text-to-eerd"
    / "google_gemini-3-flash-preview"
    / "hard_quarter_annotation"
)
GEMINI = "google/gemini-3-flash-preview"
ANNOTATION = RESEARCH.parent / "annotation"
DIAGRAMS_ROOT = RESEARCH / "Dataset" / "Real-world" / "Diagrams"
HARD_PNG = RESEARCH / "Dataset" / "Generated" / "Graphviz" / "Graphviz-hard"


def select_ids(seed: int = 42) -> Dict[str, Any]:
    """Deterministic books + half internet + quarter hard subsample."""
    ds = UnifiedDataset.load()
    books = sorted(r.id for r in ds.records if r.source == "books")
    internet = sorted(r.id for r in ds.records if r.source == "internet")
    hard = sorted(r.id for r in ds.records if r.source == "generated_hard")
    rng = random.Random(seed)
    ih = internet[:]
    rng.shuffle(ih)
    ih = sorted(ih[: len(internet) // 2])
    hh = hard[:]
    rng.shuffle(hh)
    hh = sorted(hh[: max(1, len(hard) // 4)])
    meta = {
        "seed": seed,
        "n_books": len(books),
        "n_internet_half": len(ih),
        "n_hard_quarter": len(hh),
        "n_total": len(books) + len(ih) + len(hh),
        "books": books,
        "internet_half": ih,
        "hard_quarter": hh,
        "all_ids": books + ih + hh,
        "match_mode": "semantic",
        "extractor": GEMINI,
    }
    SCALE.mkdir(parents=True, exist_ok=True)
    IDS_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_meta() -> Dict[str, Any]:
    if IDS_PATH.exists():
        return json.loads(IDS_PATH.read_text(encoding="utf-8"))
    return select_ids()


def phase_extract_hard(skip_existing: bool = True) -> None:
    """Gemini extract for hard-quarter IDs only."""
    from run_scale_sequence import extract_one, has_real_pipeline

    meta = load_meta()
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    hard_ids = meta["hard_quarter"]
    HARD_PIPE.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    t0 = time.time()
    for i, rid in enumerate(hard_ids, 1):
        rec = by_id.get(rid)
        if not rec:
            rows.append({"id": rid, "ok": False, "error": "missing record"})
            continue
        if skip_existing and has_real_pipeline(HARD_PIPE, rid):
            print(f"  [{i}/{len(hard_ids)}] skip {rid}", flush=True)
            rows.append({"id": rid, "ok": True, "skipped": True})
            continue
        print(f"  [{i}/{len(hard_ids)}] extract {rid}", flush=True)
        row = extract_one(rec, GEMINI, HARD_PIPE, fallback=None)
        rows.append(row)
        print(
            f"    -> ok={row.get('ok')} model={row.get('extractor_model')} "
            f"{row.get('elapsed_s')}s",
            flush=True,
        )
    summary = {
        "pipe": str(HARD_PIPE),
        "n": len(hard_ids),
        "ok": sum(1 for r in rows if r.get("ok")),
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }
    (SCALE / "hard_extract_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("n", "ok", "elapsed_s", "pipe")}, indent=2))


def phase_build_pack(max_miss: int = 4, max_extra: int = 4) -> None:
    """Build semantic residual pack for the full subsample."""
    import build_atomic_fact_pack as b

    meta = load_meta()
    prefer = ["relationship", "entity", "attribute", "cardinality", "isa", "key"]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.with_gold()}
    books_pipe = b.MODELS["gemini"]["pipe"]

    out = SCALE / "atomic_fact_pack"
    out.mkdir(parents=True, exist_ok=True)
    samples: List[dict] = []
    items: List[dict] = []
    skipped = 0
    for rid in meta["all_ids"]:
        rec = by_id.get(rid)
        if not rec:
            skipped += 1
            continue
        pipe_dir = HARD_PIPE if rid.startswith("generated-hard-") else books_pipe
        pred = b.load_pred(pipe_dir, rid)
        if pred is None:
            print(f"[skip-no-pred] {rid}", flush=True)
            skipped += 1
            continue
        try:
            sample = b.build_sample(rec, pred, max_miss, max_extra, prefer)
        except Exception as exc:
            print(f"[skip] {rid}: {exc}", flush=True)
            skipped += 1
            continue
        if not sample:
            skipped += 1
            continue
        # Prefer original gold diagram paths when available
        diagram = b.resolve_diagram(rec)
        if diagram:
            sample["diagram_path"] = diagram
        samples.append(sample)
        items.extend(sample["items"])

    (out / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (out / "items.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    b.write_apps_script(items, out)
    (SCALE / "pack_summary.json").write_text(
        json.dumps(
            {
                "n_samples": len(samples),
                "n_items": len(items),
                "skipped": skipped,
                "match_mode": "semantic",
                "out": str(out),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "n_samples": len(samples),
                "n_items": len(items),
                "skipped": skipped,
                "out": str(out),
            },
            indent=2,
        )
    )


def resolve_gold_image(sid: str) -> Optional[Path]:
    """Locate original gold diagram image for a sample id."""
    if sid.startswith("internet-"):
        num = sid.split("-", 1)[1]
        for folder in ("Internet", "Internet-Silber", "Internet-Graphviz"):
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                cand = DIAGRAMS_ROOT / folder / f"{num}{ext}"
                if cand.exists():
                    return cand
    elif sid.startswith("books-"):
        rest = sid[len("books-") :]
        name, num = rest.rsplit("_", 1)
        author_map = {
            "elmasri": "ElMasri",
            "lewis": "Lewis",
            "ramakrishnan": "Ramakrishnan",
            "rob_coronel": "Rob Coronel",
            "garcia_molina": "Garcia Molina",
        }
        author = author_map.get(name, name.replace("_", " ").title())
        stem = f"{author} {num}"
        for folder in ("Books", "Books-Silber", "Books-Graphviz"):
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                cand = DIAGRAMS_ROOT / folder / f"{stem}{ext}"
                if cand.exists():
                    return cand
    elif sid.startswith("generated-hard-"):
        stem = sid.replace("generated-hard-", "")
        for folder in (HARD_PNG, HARD_PNG.parent / "Graphviz-med"):
            for ext in (".png", ".jpg"):
                cand = folder / f"{stem}{ext}"
                if cand.exists():
                    return cand
    return None


def phase_sync_annotation() -> None:
    """Copy pack + gold diagrams into shareable annotation/ folder."""
    src = SCALE / "atomic_fact_pack"
    if not (src / "samples.json").exists():
        raise SystemExit("pack missing — run --phase build_pack first")

    ANNOTATION.mkdir(parents=True, exist_ok=True)
    data = ANNOTATION / "data"
    diagrams = ANNOTATION / "diagrams"
    scripts = ANNOTATION / "scripts"
    examples = ANNOTATION / "examples"
    for d in (data, diagrams, scripts, examples):
        d.mkdir(parents=True, exist_ok=True)

    samples = json.loads((src / "samples.json").read_text(encoding="utf-8"))
    items = json.loads((src / "items.json").read_text(encoding="utf-8"))

    keep = set()
    mapping: Dict[str, str] = {}
    missing_diag = []
    for s in samples:
        sid = s["sample_id"]
        img = resolve_gold_image(sid)
        if not img:
            missing_diag.append(sid)
            continue
        dest = diagrams / f"{sid}{img.suffix.lower()}"
        shutil.copy2(img, dest)
        rel = f"diagrams/{dest.name}"
        s["diagram_relpath"] = rel
        s["diagram_path"] = str(dest)
        mapping[sid] = rel
        keep.add(dest.name)

    for p in diagrams.iterdir():
        if p.is_file() and p.name not in keep:
            p.unlink()

    for it in items:
        if it["sample_id"] in mapping:
            it["diagram_relpath"] = mapping[it["sample_id"]]

    (data / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (data / "items.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    with (data / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    shutil.copy2(src / "google_forms_apps_script.js", scripts / "google_forms_apps_script.js")
    shutil.copy2(CODES / "build_atomic_fact_pack.py", scripts / "build_atomic_fact_pack.py")
    shutil.copy2(CODES / "run_annotation_scale.py", scripts / "run_annotation_scale.py")

    # Keep existing page-based annotator if present; otherwise leave as-is
    if not (ANNOTATION / "annotator.html").exists():
        raise SystemExit("annotation/annotator.html missing — restore UI before sync")

    # Example sheet
    if samples:
        s0 = samples[0]
        lines = [
            f"# Example — `{s0['sample_id']}` (semantic residuals)",
            "",
            f"**Gold diagram:** `{s0.get('diagram_relpath')}`",
            "",
        ]
        for it in s0["items"]:
            lines.append(f"### [{it['bucket'].upper()}] {it['prompt']}")
            lines.append("")
            for o in it["options"]:
                lines.append(f"- [ ] {o['label']}")
            lines.append("")
        for old in examples.glob("EXAMPLE_*.md"):
            old.unlink()
        (examples / f"EXAMPLE_{s0['sample_id']}.md").write_text("\n".join(lines), encoding="utf-8")

    readme = f"""# Annotation pack — atomic fact verification (scaled)

**Corpus (seed 42):** all books ({load_meta()['n_books']}) + half internet ({load_meta()['n_internet_half']}) + 1/4 hard ({load_meta()['n_hard_quarter']})  
**Samples with items:** {len(samples)} · **Items:** {len(items)} · **match_mode:** semantic  
**Missing diagrams:** {len(missing_diag)}

## Quick start

```bash
cd annotation
python3 -m http.server 8765
```

Open http://localhost:8765/annotator.html — one diagram + questions per page.

## Question logic

Items are residuals after **semantic** matching (synonyms already removed).

| Bucket | Yes | No |
|--------|-----|----|
| missed | Confirmed miss | Not in diagram / matcher error |
| extra | Valid / matcher error | Confirmed hallucination |
"""
    (ANNOTATION / "README.md").write_text(readme, encoding="utf-8")

    # zip
    root = ANNOTATION.parent
    zip_path = root / "annotation.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(root / "annotation"), "zip", root_dir=root, base_dir="annotation")

    print(
        json.dumps(
            {
                "samples": len(samples),
                "items": len(items),
                "diagrams": len(keep),
                "missing_diagrams": missing_diag[:10],
                "n_missing_diagrams": len(missing_diag),
                "annotation": str(ANNOTATION),
                "zip": str(zip_path),
            },
            indent=2,
        )
    )


def phase_baseline_refine(resume: bool = True) -> None:
    """
    Baseline pipes (books/internet already in all_ready_326; hard from extract_hard)
    then Q2 verify-then-refine on the full subsample.
    """
    import subprocess
    import sys

    meta = load_meta()
    ids_path = IDS_PATH
    out_subdir = "annotation_scale_147"
    cmd = [
        sys.executable,
        "-u",
        str(CODES / "run_q2_verify_refine.py"),
        "--model",
        GEMINI,
        "--ids-file",
        str(ids_path),
        "--out-subdir",
        out_subdir,
    ]
    if resume:
        cmd.append("--resume")
    print("[*] Q2 baseline+refine:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(CODES))
    print(f"[ok] q2 → {RESEARCH / 'Experiments/eval_methods/q2_verify_refine' / 'google_gemini-3-flash-preview' / out_subdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        default="all",
        choices=[
            "select",
            "extract_hard",
            "baseline_refine",
            "build_pack",
            "sync_annotation",
            "all",
            "extract_and_refine",
        ],
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-miss", type=int, default=4)
    ap.add_argument("--max-extra", type=int, default=4)
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    if args.phase in ("select", "all", "extract_and_refine"):
        meta = select_ids(args.seed)
        print(json.dumps({k: meta[k] for k in ("n_books", "n_internet_half", "n_hard_quarter", "n_total")}, indent=2))
    if args.phase in ("extract_hard", "all", "extract_and_refine"):
        phase_extract_hard(skip_existing=not args.no_skip)
    if args.phase in ("baseline_refine", "extract_and_refine"):
        phase_baseline_refine(resume=True)
    if args.phase in ("build_pack", "all"):
        phase_build_pack(args.max_miss, args.max_extra)
    if args.phase in ("sync_annotation", "all"):
        phase_sync_annotation()


if __name__ == "__main__":
    main()
