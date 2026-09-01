# Step 0 Validation — Do Not Scale Until Resolved

**Date:** 2026-07-13  
**Goal:** Validate metrics on the current 19 before any stratified scale-up.

---

## Verdict (read this first)

**The pilot numbers in `EVAL_METHODS_REPORT.md` (cycle 0.863, node F1 1.0, etc.) are not trustworthy for model quality.**

Root cause: all 19 files under `Experiments/text-to-eerd/test/*/pipeline.json` have:

```json
"extractor_model": "mock"
```

i.e. **gold was copied as the prediction**. Challenge-2 and cycle-consistency scores measured “gold vs gold,” not a real text→diagram model.

| Question | Answer |
|----------|--------|
| Can we scale to 150–250 now? | **No** — not until metrics run on **real** extractions |
| Are perfect scores metric bugs or genuine? | **Both:** mock contamination + 1 real F1 bug + GED/casing mismatch |
| Is cycle 0.863 trustworthy? | **No** on mock data; remeasured via live self-consistency below |

---

## Audit findings (hand + automatic check of the 19)

### Finding A — Mock contamination (blocking)

- **19/19** pipelines tagged `extractor_model=mock`
- **9/19** are **literal** gold copies (`literal_canonical_eq_gold=True`)
- Remaining 10 differ only by cosmetic renames (e.g. `has`→`Has`, `Airplane Type`→`Airplane_Type`) after mock canonicalize

**Implication:** whitelist extras=0, node F1=1, fact F1≈1, high cycle score are **artifacts of the mock**, not evidence the metrics or the model work.

Only one non-mock pipeline found elsewhere:  
`text-to-eerd/openai_gpt-oss-20b-free/test/internet-58/` (`openai/gpt-oss-20b:free`).

### Finding B — Empty-edge F1 bug (fixed)

`internet-1` reported `edge_f1=0.0` with `GED=0` and `fact_f1=1.0`.

Cause: ISA relationships with **empty subclass lists** → both gold and pred edge sets empty →  
`edge_precision = 0 / 0` handled as `0.0`.

**Fix:** vacuous match — if both edge sets empty, edge precision/recall = **1.0**  
(`eer/eval_methods/decomposed.py`).

### Finding C — GED vs fact F1 inconsistency (fixed)

GED used **raw** labels; fact F1 uses **normalized** labels. So cases like:

- `publish` vs `Publish`
- `Airplane Type` vs `Airplane_Type`

got `fact_f1=1.0` but `ged_normalized` up to **0.72** — GED was counting cosmetic noise.

**Fix:** default GED now normalizes labels (case / `_` / space / cardinality synonyms) and also reports `ged_raw_*` for diagnostics (`eer/evaluator.py`).

After fix (still on mock graphs — structure match expected near-perfect when only casing differs):

| Record | edge_f1 (after) | ged_norm (label-norm) | ged_raw_norm |
|--------|-----------------|------------------------|--------------|
| internet-1 | 1.0 | 0.0 | 0.0 |
| books-elmasri_6 | 1.0 | 0.0 | 0.182 |
| internet-48 | 1.0 | 0.0 | 0.171 |
| internet-8 | 1.0 | 0.0 | 0.727 |

### Finding D — Whitelist never stressed

With mock/near-gold preds, `extra_facts=0` everywhere — the whitelist path was **never exercised**. It needs synthetic/hard preds that invent PKs/junctions/hallucinated entities.

### Finding E — Size distribution of the 19

Entity+relation counts range **5–18** (mean ≈10.7). Not tiny-trivial only, but still books/internet “clean” tier only — no synthetic / hard stratum.

---

## Self-consistency / real cycle check (in progress)

Script: `Research/Codes/run_step0_self_consistency.py`  
Output: `Experiments/eval_methods/step0_self_consistency/`  
Log: `Experiments/eval_methods/step0_self_consistency_run.log`

Protocol:

1. Ignore mock pipelines.
2. For each of the 19 texts, run extractor **N=3** times (`temperature=0.7`) with `inclusionai/ling-2.6-flash`.
3. Score cycle-consistency per sample + self-consistency variance across samples.

**How to interpret once ready:**

| Pattern | Meaning |
|---------|---------|
| High mean F1 + **low** ambiguity | Text is determinate and reconstructible |
| High mean F1 + **high** ambiguity | Reconstructor priors filling gaps differently → **don’t trust single-shot cycle** |
| Low mean F1 + low ambiguity | Faithful failure (text missing info) |
| Low mean F1 + high ambiguity | Underspecified text |

### Early signal (1/19 done while run continues)

`books-elmasri_2` with live Ling-2.6-flash ×3:

| Metric | Mock pilot | Live re-extract |
|--------|------------|-----------------|
| mean cycle score | ~0.86 (global mock) | **0.52** |
| mean F1 vs gold | ~1.0 | **0.87** |
| ambiguity score | n/a (n=1 mock) | **0.015** (low) |

**Reading:** cycle was inflated by mock. On this record, ambiguity is low (reconstructor consistent) but cycle/F1 drop — points to **text information loss**, not prior-filling noise. Treat this as provisional until all 19 finish.

Until the full run completes, treat cycle 0.863 as **void**.

```bash
# resume / re-run
cd Research/Codes
python3 run_step0_self_consistency.py --n 3 --resume
```

---

## Metric fix decisions (Step 0 gate)

| Issue | Decision | Status |
|-------|----------|--------|
| Mock pipelines used as “model output” | **Never** use for reported results; regenerate with real extractor | Blocking for Step 1 |
| Empty-edge F1 → 0 | Vacuous 1.0 when both empty | **Fixed** |
| GED casing noise | Label-normalized GED by default + raw diagnostic | **Fixed** |
| Whitelist untested | Keep; must validate once real/hard preds exist | Pending real data |
| LLM-as-judge 4-way pilot | Spread was small; still OK to pick Llama-primary / Mistral-subsample **after** real preds | Deferred to Step 2 |
| Scale to 150–250 | **Hold** until (1) real extractions on 19, (2) self-consistency summary, (3) no further metric bugs | Blocked |

---

## What this means for Steps 1–3 (unchanged, reordered)

Your planned sequence is right; Step 0 just found a **harder** bug than a soft metric nit:

1. **Finish Step 0** — wait for self-consistency summary; confirm metrics on **real** reconstructions for the 19.
2. **Step 1** — stratified scale (tier × difficulty), including synthetic + hard, with **real** text generation + **real** extraction (no `--mock`).
3. **Step 2** — one primary judge (Llama 3.1 8B) + Mistral subsample.
4. **Step 3** — core vs diagnostic metric reporting as planned.

---

## Artifact index

| Path | Content |
|------|---------|
| `step0_audit_sizes.json` | Per-record size + perfect-score flags |
| `STEP0_VALIDATION.md` | This document |
| `step0_self_consistency/` | Live reconstructor variance (when complete) |
| `run_step0_self_consistency.py` | Resumable runner |

---

## Checklist before declaring Step 0 done

- [x] Perfect-score audit
- [x] Found mock contamination
- [x] Fixed empty-edge F1
- [x] Fixed GED label normalization
- [ ] Self-consistency finished on all 19 *(superseded — see scaled run)*
- [x] Update `EVAL_METHODS_REPORT.md` with “pilot invalidated” banner
- [ ] Re-run core automatic metrics on **real** extractions *(in progress via scaled free run)*

## Superseding scale-up (started)

See [`SCALED_FREE_EXPERIMENTS.md`](SCALED_FREE_EXPERIMENTS.md): real free-model extract + eval + self-consistency on **all 147** ready books/internet records (small/medium/large), not only the 19 mock test set.
