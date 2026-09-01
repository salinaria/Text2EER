# Q2 — Verify-then-Refine (High-Text Procedural)

**Status:** Scale cohort ✅ (Gemini Flash, **n=147**) · accept-if-node-preserved guard ✅ · full114 archived · half57 archived  
**Date:** 2026-08-01 (scale) / 2026-07-27 (full114) / 2026-07-21 (half)  
**Paper section:** Complete Report §5.15  
**Runner:** `Research/Codes/run_q2_verify_refine.py` · guard scorer `Research/Codes/apply_q2_node_guard.py`  
**Artifacts:** `Research/Experiments/eval_methods/q2_verify_refine/google_gemini-3-flash-preview/`

---

## Motivation (after Q1)

Q1 showed structural failure is **text-driven** and procedural failure is **model-driven**. The cleanest test that prompting can fix a *model-side* failure is therefore:

1. Hold text fixed (or use already-complete technical texts).  
2. Intervene only on the **procedural** axis (verify checklist → refine extract).  
3. Require that **node F1 does not collapse**.

---

## Design

| Slot | Choice |
|------|--------|
| Scale cohort (primary) | All **books** (48) + **½ internet** (50) + **¼ generated_hard** (49) · seed 42 |
| Prior high-text cohort | `core_triple_recall ≥ 0.85` on Gemini ×326 → **n=114** |
| Baseline | Existing `pipeline.json` (books/internet `all_ready_326`; hard `hard_quarter_annotation`) |
| Verify | Offline procedural rules (PK, M:N/junction, weak identifying) |
| Refine | Second LLM call with draft + failed-rule feedback |
| Guard | `--skip-if-clean` plus post-hoc `accept-if-node-preserved` scoring |
| Primary DV | `procedural_accuracy` |
| Secondary | `node_f1` / `edge_f1` |

Hard-quarter baseline extracts: **49/49** OK (`text-to-eerd/google_gemini-3-flash-preview/hard_quarter_annotation/`).

---

## Scale cohort (n=147) ✅ — primary

| Metric | Baseline | Refined | Δ |
|--------|--------:|--------:|--:|
| Procedural mean | 0.548 | **0.938** | **+0.390** |
| Node F1 mean | 0.894 | 0.899 | **+0.005** |
| Edge F1 mean | 0.730 | 0.726 | −0.003 |
| Improved / same / worse (proc) | | | **78 / 69 / 0** |
| Skip-if-clean | | | **58** skipped |

### By source

| Source | n | Proc base→ref | Δ proc | Node base→ref | Δ node | ↑ / = / ↓ |
|--------|--:|--------------:|-------:|--------------:|-------:|-----------|
| Books | 48 | 0.500→0.958 | **+0.458** | 0.880→0.882 | +0.002 | 26 / 22 / 0 |
| Internet (½) | 50 | 0.470→0.930 | **+0.460** | 0.829→0.846 | +0.017 | 24 / 26 / 0 |
| Hard (¼) | 49 | 0.673→0.925 | **+0.252** | 0.976→0.970 | −0.006 | 28 / 21 / 0 |

**Reading.** On this mixed real+hard cohort, verify-then-refine lifts procedural by **~+0.39** with **node/edge essentially flat** and **zero procedural regressions**. Stronger than the Spider-heavy full114 mix on the structure guardrail.

Artifacts: `…/annotation_scale_147/` (`summary.json`, `per_record.json`, `by_source.json`).

### Accept-if-node-preserved guard

The guard accepts a refined diagram only when `refined.node_f1 >= baseline.node_f1`; otherwise it falls back to the baseline diagram. This is an offline scorer over existing baseline/refined outputs, so it does not change the original unguarded Q2 result.

| Cohort | n | Accepted | Rejected | Proc base→ref | Proc base→guard | Node base→ref | Node base→guard | Edge base→ref | Edge base→guard |
|--------|--:|---------:|---------:|--------------:|----------------:|--------------:|----------------:|--------------:|----------------:|
| Scale 147 | 147 | 145 | 2 | 0.548→0.938 | **0.548→0.933** | 0.894→0.899 | **0.894→0.901** | 0.730→0.726 | **0.730→0.731** |
| Full114 | 114 | 101 | 13 | 0.557→0.860 | **0.557→0.842** | 0.963→0.915 | **0.963→0.963** | 0.795→0.709 | **0.795→0.797** |
| Half57 | 57 | 57 | 0 | 0.588→0.921 | **0.588→0.921** | 0.956→0.956 | **0.956→0.956** | 0.763→0.778 | **0.763→0.778** |

**Reading.** The guard turns the earlier full114 regression into the intended methodological story: procedural feedback is useful, but structural acceptance must be checked. On the primary 147 cohort, only **2/147** refined diagrams are rejected; the guarded result preserves almost all procedural gain while improving both node and edge guardrails.

Artifacts: `guarded_summary.json`, `guarded_per_record.json`, and top-level `guarded_compare.json`.

---

## Prior full high-text (n=114) — archived comparison

| Metric | Baseline | Refined | Δ |
|--------|--------:|--------:|--:|
| Procedural mean | 0.557 | **0.860** | **+0.303** |
| Node F1 mean | 0.963 | 0.915 | **−0.047** |
| Improved / same / worse (proc) | | | **43 / 70 / 1** |
| Skip-if-clean | | | **16** skipped |

- First 57 (half, mostly books/internet): Δ proc **+0.333**, Δ node **0.000**.  
- Second 57 (Spider-heavier): Δ proc **+0.272**, Δ node **−0.095**.  
- Structure regressions concentrate on Spider IDs (e.g. `benchmark-spider_twitter_1`).
- The node-preservation guard rejects **13/114** full114 refinements and removes the mean node drop while retaining a large procedural gain (**+0.285**).

### Half-pilot (n=57) — still valid

| Metric | Baseline | Refined | Δ |
|--------|--------:|--------:|--:|
| Procedural mean | 0.588 | **0.921** | **+0.333** |
| Node F1 mean | 0.956 | 0.956 | 0.000 |
| Improved / same / worse | | | **22 / 34 / 1** |

Artifacts: `…/full114/`, `…/half57/`.

---

## Atomic fact-verification pack (companion)

Semantic-match residuals for human annotation on the same seed-42 subsample:

| | |
|--|--|
| Samples with items | **139** (8 perfect after semantic match) |
| Binary items | **960** |
| Match mode | **semantic** (not exact) |
| Share folder | `annotation/` · `annotation.zip` |

Builder: `Research/Codes/run_annotation_scale.py` · `build_atomic_fact_pack.py`.

---

## Files

| Path | Role |
|------|------|
| `…/annotation_scale_147/summary.json` | **Primary** scale aggregates |
| `…/annotation_scale_147/per_record.json` | Per-ID baseline/refined |
| `…/annotation_scale_147/by_source.json` | Books / internet / hard split |
| `…/annotation_scale_147/guarded_summary.json` | Node-preserved guard summary |
| `…/full114/` | Prior high-text ×326 cohort |
| `…/full114/guarded_summary.json` | Guarded full114 comparison |
| `…/half57/` | Archived half-pilot |
| `…/guarded_compare.json` | Combined guard results |
| `validation/annotation_scale/` | ID list + hard extract log + fact pack |

```bash
# Scale cohort (after hard pipes exist)
python3 Research/Codes/run_annotation_scale.py --phase extract_and_refine

# Or Q2 alone
python3 Research/Codes/run_q2_verify_refine.py \
  --model google/gemini-3-flash-preview \
  --ids-file Research/Experiments/eval_methods/validation/annotation_scale/sample_ids.json \
  --out-subdir annotation_scale_147 --resume

# Offline accept/reject guard over existing outputs
python3 Research/Codes/apply_q2_node_guard.py
```

---

## Link to Q1

| Q1 finding | Scale n=147 | Full114 |
|------------|-------------|---------|
| Procedural failure is model-side | ✅ Δ proc +0.39 | ✅ Δ proc +0.30 |
| Structure can stay intact under refine | ✅ guarded node +0.007 | ✅ guard removes −0.047 node drop |
| Register tax is separate | Independent — noise-menu / rewrite | same |
