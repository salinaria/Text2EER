#!/usr/bin/env python3
"""
Build an atomic fact-verification annotation pack for Google Forms / local UI.

For each sample: gold diagram path + residual missed/extra facts AFTER semantic
matching (not exact string match). Soft-aligned synonyms (e.g. Cname↔company_name,
one↔1) are treated as matched and excluded from annotation. Annotators only
verify remaining residuals against the gold diagram image — binary checkboxes.

Usage::
    python3 build_atomic_fact_pack.py --model gemini --limit 20 --max-miss 5 --max-extra 5
    python3 build_atomic_fact_pack.py --model gpt --ids books-elmasri_10 internet-12

Outputs under Experiments/eval_methods/validation/atomic_fact_pack/:
  items.jsonl          — one verification item per line (form questions)
  samples.json         — per-sample bundle (diagram + items)
  google_forms_apps_script.js  — paste into script.google.com to create the Form
  README.md            — how to run
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from eer import UnifiedDataset, from_dict
from eer.facts import Fact, extract_facts
from eer.semantic_match import match_facts_semantic

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "validation" / "atomic_fact_pack"
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"

MODELS = {
    "gemini": {
        "pipe": PIPE_ROOT / "google_gemini-3-flash-preview" / "all_ready_326",
        "eval": EVAL / "scale_up" / "google_gemini-3-flash-preview_326" / "per_record.json",
    },
    "gpt": {
        "pipe": PIPE_ROOT / "openai_gpt-5.3-chat" / "all_ready_326",
        "eval": EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json",
    },
    "qwen": {
        "pipe": PIPE_ROOT / "qwen_qwen3.7-plus" / "all_ready_326",
        "eval": EVAL / "scale_up" / "qwen_qwen3.7-plus_326" / "per_record.json",
    },
}


def fact_label(f: Fact) -> str:
    """Human-readable one-line fact for the form checkbox."""
    k, p = f.kind, f.payload
    if k == "entity":
        return f"entity `{p[0]}`"
    if k == "attribute":
        return f"attribute `{p[1]}` on entity `{p[0]}`"
    if k == "relationship" and len(p) >= 3:
        return f"relationship `{p[1]}` ──[{p[0]}]──> `{p[2]}`"
    if k == "cardinality" and len(p) >= 3:
        return f"cardinality `{p[2]}` on `{p[0]}`–`{p[1]}`"
    if k == "participation" and len(p) >= 3:
        return f"participation `{p[2]}` on `{p[0]}`–`{p[1]}`"
    if k == "isa" and len(p) >= 2:
        return f"ISA `{p[1]}` is-a `{p[0]}`"
    if k == "key" and len(p) >= 2:
        return f"primary key `{p[1]}` on `{p[0]}`"
    if k == "weak":
        return f"weak entity `{p[0]}`"
    return f"{k} {list(p)}"


def resolve_diagram(rec) -> Optional[str]:
    """Return best available gold diagram image path (relative to RESEARCH)."""
    paths = getattr(rec, "diagram_paths", None) or {}
    for key in ("graphviz", "jpg", "png", "image", "erd"):
        p = paths.get(key)
        if not p:
            continue
        path = Path(p)
        if not path.is_absolute():
            path = RESEARCH / path
        if path.exists():
            try:
                return str(path.resolve().relative_to(RESEARCH.resolve()))
            except ValueError:
                return str(path)
    # generated_hard PNGs
    if rec.id.startswith("generated-hard-") or rec.source == "generated_hard":
        stem = rec.id.replace("generated-hard-", "").replace("generated_hard-", "")
        for folder in (
            RESEARCH / "Dataset" / "Generated" / "Graphviz" / "Graphviz-hard",
            RESEARCH / "Dataset" / "Generated" / "Graphviz" / "Graphviz-med",
        ):
            for ext in (".png", ".jpg"):
                cand = folder / f"{stem}{ext}"
                if cand.exists():
                    return str(cand.relative_to(RESEARCH))
    return None


def render_gold_diagram(rec, out_dir: Path) -> Optional[str]:
    """Render gold graph to PNG under pack/diagrams/ (Crow's Foot DOT via graphviz)."""
    diagrams = out_dir / "diagrams"
    diagrams.mkdir(parents=True, exist_ok=True)
    dest = diagrams / f"{rec.id}.png"
    if dest.exists():
        return str(dest.relative_to(RESEARCH))
    try:
        from graphviz import Source

        from eer.render import render_crows_foot_dot

        dot = render_crows_foot_dot(rec.to_graph(), title=rec.id)
        Source(dot).render(
            filename=str(dest.with_suffix("")),
            format="png",
            cleanup=True,
        )
    except Exception as exc:
        print(f"[render-fail] {rec.id}: {exc}")
        return None
    if dest.exists():
        return str(dest.relative_to(RESEARCH))
    for cand in diagrams.glob(f"{rec.id}*"):
        if cand.suffix.lower() in (".png", ".jpg", ".svg"):
            return str(cand.relative_to(RESEARCH))
    return None


def load_pred(pipe_dir: Path, rid: str):
    p = pipe_dir / rid / "pipeline.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    can = data.get("canonical")
    if not can:
        return None
    return from_dict(can)


def build_sample(
    rec,
    pred,
    max_miss: int,
    max_extra: int,
    prefer_kinds: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Build annotation items from residuals after semantic (not exact) matching."""
    gold = rec.to_graph()
    g_facts = extract_facts(gold)
    p_facts = extract_facts(pred)
    gold_by_c = {f.canonical(): f for f in g_facts}
    pred_by_c = {f.canonical(): f for f in p_facts}

    # Residuals AFTER soft synonym / cardinality alignment — what humans should check.
    sem = match_facts_semantic(p_facts, g_facts)
    missed = {gold_by_c[c] for c in sem.missed if c in gold_by_c}
    extras = {pred_by_c[c] for c in sem.extras if c in pred_by_c}

    def pick(facts: set, n: int) -> List[Fact]:
        ordered = sorted(
            facts,
            key=lambda f: (
                0 if f.kind in prefer_kinds else 1,
                f.kind,
                f.payload,
            ),
        )
        return ordered[:n]

    miss_pick = pick(missed, max_miss)
    extra_pick = pick(extras, max_extra)
    if not miss_pick and not extra_pick:
        return None

    diagram = resolve_diagram(rec)
    items: List[Dict[str, Any]] = []
    for i, f in enumerate(miss_pick):
        items.append(
            {
                "item_id": f"{rec.id}::miss::{i}",
                "sample_id": rec.id,
                "bucket": "missed",
                "kind": f.kind,
                "payload": list(f.payload),
                "match_mode": "semantic",
                "prompt": (
                    f"Does the {fact_label(f)} exist in the gold diagram image?"
                ),
                "options": [
                    {"value": "yes_confirmed_miss", "label": "Yes (Confirmed Miss)"},
                    {
                        "value": "no_matcher_error",
                        "label": "No (Not in diagram / Matcher Error)",
                    },
                ],
            }
        )
    for i, f in enumerate(extra_pick):
        items.append(
            {
                "item_id": f"{rec.id}::extra::{i}",
                "sample_id": rec.id,
                "bucket": "extra",
                "kind": f.kind,
                "payload": list(f.payload),
                "match_mode": "semantic",
                "prompt": (
                    f"Does the {fact_label(f)} exist in the gold diagram image?"
                ),
                "options": [
                    {
                        "value": "no_confirmed_hallucination",
                        "label": "No (Confirmed Hallucination)",
                    },
                    {
                        "value": "yes_valid_or_matcher_error",
                        "label": "Yes (Valid Element / Matcher Error)",
                    },
                ],
            }
        )

    return {
        "sample_id": rec.id,
        "source": rec.source,
        "diagram_path": diagram,
        "match_mode": "semantic",
        "n_gold_facts": len(g_facts),
        "n_pred_facts": len(p_facts),
        "n_matched_exact": sem.n_exact,
        "n_matched_soft": sem.n_soft,
        "n_matched": sem.n_matched,
        "n_missed_total": len(missed),
        "n_extra_total": len(extras),
        "items": items,
    }


APPS_SCRIPT = r'''/**
 * Atomic Fact-Verification — Google Form builder
 *
 * SETUP
 * 1. Open https://script.google.com → New project
 * 2. Paste this entire file
 * 3. File → Save
 * 4. (Optional) Upload gold diagram images to a Drive folder; set DRIVE_FOLDER_ID
 * 5. Paste your items below into ITEMS_JSON (or upload items.json as a Drive file
 *    and set ITEMS_FILE_ID)
 * 6. Run → createAtomicFactForm
 * 7. Authorize when prompted; open the Form URL from the log / Drive
 *
 * Form UX per sample section:
 *   - Title with sample_id
 *   - Optional image (if Drive file named {sample_id}.jpg|.png found)
 *   - Missed items: Yes (Confirmed Miss) / No (Not in diagram / Matcher Error)
 *   - Extra items: No (Confirmed Hallucination) / Yes (Valid / Matcher Error)
 *   Items are residuals AFTER semantic matching (not exact string match).
 */

// Paste a JSON array of items from items.json (or leave empty and use ITEMS_FILE_ID)
var ITEMS_JSON = [];
// Or set to a Drive file id containing the items.json array
var ITEMS_FILE_ID = '';
// Optional: Drive folder containing gold diagram images named like books-elmasri_10.jpg
var DRIVE_FOLDER_ID = '';

var FORM_TITLE = 'TTD Atomic Fact-Verification (Gold Diagram)';
var FORM_DESC =
  'Look ONLY at the gold diagram image. For each claim, check whether that ' +
  'element appears in the image. ~15 seconds per item. No need to read long text.';

function createAtomicFactForm() {
  var items = loadItems_();
  if (!items.length) {
    throw new Error('No items loaded. Paste into ITEMS_JSON or set ITEMS_FILE_ID.');
  }

  var form = FormApp.create(FORM_TITLE);
  form.setDescription(FORM_DESC);
  form.setCollectEmail(true);
  form.setProgressBar(true);
  form.setConfirmationMessage('Thanks — response recorded.');

  // Group by sample_id
  var bySample = {};
  items.forEach(function (it) {
    if (!bySample[it.sample_id]) bySample[it.sample_id] = [];
    bySample[it.sample_id].push(it);
  });

  var sampleIds = Object.keys(bySample).sort();
  sampleIds.forEach(function (sid, idx) {
    if (idx > 0) {
      form.addPageBreakItem().setTitle('Sample ' + (idx + 1) + ' / ' + sampleIds.length);
    }
    var section = form.addSectionHeaderItem();
    section.setTitle('Sample: ' + sid);
    section.setHelpText(
      '🖼️ Gold diagram for ' + sid + '. Answer each checkbox from the image only.'
    );

    // Try attach image from Drive folder
    var img = findImage_(sid);
    if (img) {
      form.addImageItem().setImage(img).setTitle('Gold diagram — ' + sid);
    } else {
      form.addParagraphTextItem()
        .setTitle('Diagram note for ' + sid)
        .setHelpText('No Drive image found. Open diagram_path from the pack README / samples.json.');
    }

    bySample[sid].forEach(function (it) {
      var q = form.addMultipleChoiceItem();
      q.setTitle('[' + it.bucket.toUpperCase() + '] ' + it.prompt);
      q.setHelpText('item_id=' + it.item_id + ' · kind=' + it.kind);
      var choices = it.options.map(function (o) {
        return q.createChoice(o.label);
      });
      q.setChoices(choices);
      q.setRequired(true);
    });
  });

  Logger.log('Form created: ' + form.getEditUrl());
  Logger.log('Published:  ' + form.getPublishedUrl());
  return form.getPublishedUrl();
}

function loadItems_() {
  if (ITEMS_JSON && ITEMS_JSON.length) return ITEMS_JSON;
  if (!ITEMS_FILE_ID) return [];
  var file = DriveApp.getFileById(ITEMS_FILE_ID);
  return JSON.parse(file.getBlob().getDataAsString());
}

function findImage_(sampleId) {
  if (!DRIVE_FOLDER_ID) return null;
  var folder = DriveApp.getFolderById(DRIVE_FOLDER_ID);
  var exts = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG'];
  for (var i = 0; i < exts.length; i++) {
    var name = sampleId + exts[i];
    var it = folder.getFilesByName(name);
    if (it.hasNext()) return it.next().getBlob();
  }
  // also try stem without prefix
  var stem = sampleId.indexOf('-') >= 0 ? sampleId.split('-').slice(1).join('-') : sampleId;
  for (var j = 0; j < exts.length; j++) {
    var it2 = folder.getFilesByName(stem + exts[j]);
    if (it2.hasNext()) return it2.next().getBlob();
  }
  return null;
}
'''


HTML_ANNOTATOR = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TTD Atomic Fact Verification</title>
<style>
  :root { --bg:#f7f7f5; --ink:#1a1a1a; --muted:#666; --yes:#0f766e; --no:#b45309; --card:#fff; }
  body { font-family: "IBM Plex Sans", system-ui, sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:24px; }
  h1 { font-size:1.4rem; margin:0 0 4px; }
  .sub { color:var(--muted); margin-bottom:20px; font-size:.9rem; }
  .card { background:var(--card); border:1px solid #e5e5e5; border-radius:8px; padding:16px 18px; margin-bottom:16px; }
  .meta { font-size:.8rem; color:var(--muted); margin-bottom:8px; }
  .prompt { font-size:1.05rem; margin:10px 0 12px; }
  .opts label { display:block; margin:6px 0; cursor:pointer; }
  button { background:var(--ink); color:#fff; border:0; padding:10px 16px; border-radius:6px; cursor:pointer; }
  button.secondary { background:#fff; color:var(--ink); border:1px solid #ccc; margin-left:8px; }
  #status { margin-top:12px; color:var(--muted); font-size:.85rem; }
  .bucket-missed { border-left:4px solid var(--no); }
  .bucket-extra { border-left:4px solid var(--yes); }
</style>
</head>
<body>
  <h1>Atomic fact verification</h1>
  <p class="sub">Load <code>items.json</code> · check against gold diagram · export CSV for IAA / verified P/R/F1</p>
  <input type="file" id="file" accept=".json,.jsonl"/>
  <button class="secondary" id="export" disabled>Export CSV</button>
  <div id="status">No pack loaded.</div>
  <div id="root"></div>
<script>
let items = [];
let answers = {};
const root = document.getElementById('root');
const status = document.getElementById('status');
const exportBtn = document.getElementById('export');

document.getElementById('file').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const text = await f.text();
  if (f.name.endsWith('.jsonl')) {
    items = text.trim().split('\n').filter(Boolean).map(JSON.parse);
  } else {
    const data = JSON.parse(text);
    items = Array.isArray(data) ? data : (data.items || []);
  }
  answers = {};
  render();
  exportBtn.disabled = false;
  status.textContent = `Loaded ${items.length} items · ${new Set(items.map(i=>i.sample_id)).size} samples`;
};

function render() {
  root.innerHTML = '';
  let last = null;
  items.forEach((it, idx) => {
    if (it.sample_id !== last) {
      const h = document.createElement('div');
      h.className = 'card';
      h.innerHTML = `<strong>Sample ${it.sample_id}</strong><div class="meta">Open gold diagram for this ID, then answer items below.</div>`;
      root.appendChild(h);
      last = it.sample_id;
    }
    const card = document.createElement('div');
    card.className = 'card bucket-' + it.bucket;
    const opts = (it.options||[]).map(o =>
      `<label><input type="radio" name="${it.item_id}" value="${o.value}"/> ${o.label}</label>`
    ).join('');
    card.innerHTML = `
      <div class="meta">${it.bucket.toUpperCase()} · ${it.kind} · ${it.item_id}</div>
      <div class="prompt">${it.prompt}</div>
      <div class="opts">${opts}</div>`;
    card.querySelectorAll('input').forEach(inp => {
      inp.onchange = () => { answers[it.item_id] = inp.value; };
    });
    root.appendChild(card);
  });
}

exportBtn.onclick = () => {
  const rows = [['item_id','sample_id','bucket','kind','answer','prompt']];
  items.forEach(it => {
    rows.push([it.item_id, it.sample_id, it.bucket, it.kind, answers[it.item_id]||'', it.prompt.replaceAll('"','""')]);
  });
  const csv = rows.map(r => r.map(c => `"${c}"`).join(',')).join('\n');
  const blob = new Blob([csv], {type:'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'atomic_fact_annotations.csv';
  a.click();
};
</script>
</body>
</html>
'''


def write_apps_script(items: List[dict], out_dir: Path) -> None:
    # Embed a compact copy so the script works without Drive file id
    compact = [
        {
            "item_id": it["item_id"],
            "sample_id": it["sample_id"],
            "bucket": it["bucket"],
            "kind": it["kind"],
            "prompt": it["prompt"],
            "options": it["options"],
        }
        for it in items
    ]
    # Apps Script has size limits; if large, keep empty and use file id
    body = APPS_SCRIPT
    if len(json.dumps(compact)) < 80_000:
        body = body.replace(
            "var ITEMS_JSON = [];",
            "var ITEMS_JSON = " + json.dumps(compact, indent=2) + ";",
        )
    (out_dir / "google_forms_apps_script.js").write_text(body, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gemini", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=20, help="Max samples (0=all)")
    ap.add_argument("--max-miss", type=int, default=5)
    ap.add_argument("--max-extra", type=int, default=5)
    ap.add_argument(
        "--prefer-kinds",
        default="relationship,entity,attribute,cardinality,isa,key",
        help="Comma-separated fact kinds to prefer in the pack",
    )
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--render-diagrams",
        action="store_true",
        help="Render gold graphs to PNG under pack/diagrams/ (needs graphviz)",
    )
    args = ap.parse_args()

    cfg = MODELS[args.model]
    prefer = [k.strip() for k in args.prefer_kinds.split(",") if k.strip()]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.with_gold()}

    if args.ids:
        ids = list(args.ids)
    else:
        # Prefer books/internet with diagrams when possible
        ids = sorted(
            rid
            for rid in by_id
            if rid.startswith(("books-", "internet-"))
            and (cfg["pipe"] / rid / "pipeline.json").exists()
        )
        # deterministic subsample
        import random

        rng = random.Random(args.seed)
        rng.shuffle(ids)
        if args.limit and args.limit > 0:
            ids = ids[: args.limit]

    OUT.mkdir(parents=True, exist_ok=True)
    samples: List[dict] = []
    items: List[dict] = []
    skipped = 0

    for rid in ids:
        rec = by_id.get(rid)
        pred = load_pred(cfg["pipe"], rid) if rec else None
        if not rec or pred is None:
            skipped += 1
            continue
        try:
            sample = build_sample(rec, pred, args.max_miss, args.max_extra, prefer)
        except Exception as exc:
            print(f"[skip] {rid}: {exc}")
            skipped += 1
            continue
        if not sample:
            skipped += 1
            continue
        if args.render_diagrams and not sample.get("diagram_path"):
            rendered = render_gold_diagram(rec, OUT)
            if rendered:
                sample["diagram_path"] = rendered
        samples.append(sample)
        items.extend(sample["items"])

    (OUT / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (OUT / "items.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    write_apps_script(items, OUT)
    (OUT / "annotator.html").write_text(HTML_ANNOTATOR, encoding="utf-8")

    readme = f"""# Atomic fact-verification pack

**Model preds:** `{args.model}`  
**Samples:** {len(samples)} · **Items:** {len(items)} · skipped={skipped}

## Can I get a Google Form?

Not from the Cursor agent directly (needs your Google account). Best path:

### Option A — Google Forms via Apps Script (recommended)

1. Open https://script.google.com → **New project**
2. Paste `{OUT.name}/google_forms_apps_script.js` (items already embedded if pack is small)
3. Optional: upload gold diagram images to a Drive folder named `{{sample_id}}.jpg`
4. Set `DRIVE_FOLDER_ID` in the script
5. Run `createAtomicFactForm` → authorize → open the Form URL from **Executions** log

### Option B — Local HTML (fastest smoke test)

1. Open `annotator.html` in a browser
2. Load `items.json`
3. Answer checkboxes → **Export CSV**

### Option C — Label Studio

Import `items.jsonl` as a custom labeling config (binary choices per item). Better IAA dashboards than Forms.

## Form logic

| Bucket | Question | Yes means | No means |
|--------|----------|-----------|----------|
| missed | Does element exist in gold image? | Confirmed miss (semantic residual correct) | Matcher / gold error |
| extra | Does element exist in gold image? | Valid / matcher error | Confirmed hallucination |

Items are **semantic-match residuals** (exact synonym soft-matches already removed).

Verified Precision / Recall / F1 come from tallying confirmed misses & hallucinations vs parser flags.

## Files

- `samples.json` — per-sample diagram path + item list
- `items.json` / `items.jsonl` — flat question list
- `google_forms_apps_script.js` — Form builder
- `annotator.html` — offline UI
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    n_with_diag = sum(1 for s in samples if s.get("diagram_path"))
    print(
        json.dumps(
            {
                "out": str(OUT),
                "model": args.model,
                "n_samples": len(samples),
                "n_items": len(items),
                "n_with_diagram_path": n_with_diag,
                "skipped": skipped,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
