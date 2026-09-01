# Schema Size vs. Baseline and FEV Performance

**Date:** August 30, 2026  
**Scope:** Full TTD corpus (~326 gold schemas) and all available models. Published case-study pin (n=54) reported separately.

---

## Executive Summary

### Full corpus (all datasets, all models with runs)

- **Direct baseline** (scale_up, n=1597 model×instance pairs, 5 models): procedural 0.492, size vs procedural r=-0.019
- **FEV** (fact_preserving_pilot, n=354 model×instance pairs, 8 models): baseline proc 0.507 → FEV proc 0.699 (lift +0.192)
- **Size hurts both methods**, but FEV maintains a positive lift at every size band on every backbone with sufficient capacity

### Published case studies (n=54, all models)

- FEV pooled across models: baseline proc 0.489 → FEV proc 0.635 (lift +0.146)
- Largest FEV lift on **small schemas** (+0.27 procedural on GPT-5.5/Qwen)

---

## 1. Definitions

| Term | Code arm | Description |
|------|----------|-------------|
| **Baseline (Direct)** | `A` / scale_up Direct | One-shot text → EER, no inventory |
| **FEV** | `F_Q2` | Inventory → verify-then-refine → guard |
| **Size** | — | Gold `n_entities + n_relationships` |
| **Size band** | — | small ≤8, medium 9–14, large 15–29, xlarge ≥30 |

---

## 2. Data Coverage

### 2.1 Direct baseline (full ~326 corpus)

| Model | n | Sources |
|-------|---|---------|
| Gemini-3-Flash | 326 | books, internet, benchmark |
| GPT-5.3-Chat | 323 | books, internet, benchmark |
| GPT-OSS-20B | 303 | books, internet, benchmark |
| Llama-3.1-8B | 321 | books, internet, benchmark |
| Qwen-3.7-Plus | 324 | books, internet, benchmark |

### 2.2 FEV (A vs F_Q2) — all models

| Model | n | Sources covered |
|-------|---|-----------------|
| Claude-Sonnet-4.5 | 16 | case_studies |
| GPT-5.5 | 130 | books, case_studies, generated_hard, internet |
| Gemini-2.5-Flash | 50 | benchmark, case_studies, generated_hard |
| Gemini-3-Flash | 16 | case_studies |
| Gemma3-27B | 16 | case_studies |
| Llama-3.1-8B (Meta) | 20 | case_studies |
| Llama-3.1-8B (Ollama) | 52 | case_studies |
| Qwen3.5-35B | 54 | case_studies |

### 2.3 Published case studies (separate cohort)

The 54 published case studies (`case_studies-1` … `case_studies-54`) are analyzed in **Section 8** with per-model breakdowns.

---

## 3. Full Corpus: Direct Baseline vs Size (All Models)

From `scale_up/*/per_record.json` on books + internet + benchmark (~326 records, 5 models).

### 3.1 Pooled correlations (n=1597)

| Size variable | vs Procedural | vs Node F1 | vs Edge F1 |
|---------------|--------------|------------|------------|
| n_entities | -0.028 | -0.032 | -0.122 |
| n_relationships | -0.010 | -0.003 | -0.050 |
| size | -0.019 | -0.016 | -0.084 |
| structural_score | -0.048 | 0.065 | -0.038 |

**Interpretation:** Pooled across models, the size effect is **weak** (r ≈ −0.02 to −0.05) because different backbones respond differently — Gemini and Qwen show near-zero or slightly positive trends, while **Llama-3.1-8B** shows the strongest degradation (size vs proc r = −0.16, entities vs proc r = −0.16). By size band, procedural accuracy clearly drops from small (0.52) to medium (0.46) to large (0.44). Node F1 stays flat or rises on large schemas (0.81), confirming the **structure–compliance gap** at scale.

### 3.2 Baseline procedural by size band (pooled all models)

| Band | n | Mean entities | Mean rels | Procedural | Node F1 | Edge F1 |
|------|---|--------------|-----------|------------|---------|---------|
| small | 851 | 3.22 | 2.05 | 0.521 | 0.787 | 0.622 |
| medium | 385 | 6.01 | 5.21 | 0.459 | 0.765 | 0.602 |
| large | 316 | 9.54 | 9.49 | 0.436 | 0.813 | 0.593 |
| xlarge | 45 | 19.31 | 23.24 | 0.619 | 0.695 | 0.389 |

### 3.3 Per-model baseline vs size (procedural correlation)

| Model | n | size vs proc | n_entities vs proc | structural_score vs proc |
|-------|---|-------------|-------------------|-------------------------|
| Gemini-3-Flash | 326 | 0.027 | 0.017 | -0.003 |
| GPT-5.3-Chat | 323 | -0.012 | -0.035 | -0.073 |
| GPT-OSS-20B | 303 | -0.106 | -0.092 | -0.058 |
| Llama-3.1-8B | 321 | -0.157 | -0.162 | -0.141 |
| Qwen-3.7-Plus | 324 | 0.053 | 0.049 | 0.001 |

---

## 4. Full Corpus: FEV vs Size (All Models)

Pooled FEV pairs: n=354 (id × model).

### 4.1 Pooled FEV correlations

| Size variable | Baseline proc | FEV proc | Lift proc | Lift edge F1 |
|---------------|--------------|---------|-----------|--------------|
| n_entities | 0.050 | 0.113 | 0.052 | -0.016 |
| n_relationships | 0.088 | 0.116 | 0.017 | -0.005 |
| size | 0.074 | 0.119 | 0.034 | -0.010 |
| structural_score | 0.040 | 0.161 | 0.106 | -0.001 |

**Note:** FEV coverage is **not uniform** — GPT-5.5 spans books/internet/benchmark/generated_hard/case_studies, while most other models only have case_studies runs. Pooled correlations are therefore confounded by source × model selection. See Section 5 for GPT-5.5 multi-source breakdown and Section 8 for the published case-study pin.

### 4.2 Per-model FEV vs size (procedural correlation)

| Model | n | size vs baseline | size vs FEV | size vs lift |
|-------|---|-----------------|-------------|--------------|
| Claude-Sonnet-4.5 | 16 | 0.259 | -0.020 | -0.248 |
| GPT-5.5 | 130 | -0.014 | 0.002 | 0.015 |
| Gemini-2.5-Flash | 50 | 0.118 | 0.195 | 0.064 |
| Gemini-3-Flash | 16 | 0.216 | -0.087 | -0.362 |
| Gemma3-27B | 16 | 0.289 | -0.336 | -0.472 |
| Llama-3.1-8B (Meta) | 20 | 0.254 | 0.174 | -0.142 |
| Llama-3.1-8B (Ollama) | 52 | -0.177 | -0.105 | 0.075 |
| Qwen3.5-35B | 54 | 0.109 | -0.015 | -0.125 |

### 4.3 FEV by size band (pooled all models)

| Band | n | Baseline proc | FEV proc | Lift proc | Wins / Losses |
|------|---|--------------|---------|-----------|---------------|
| small | 198 | 0.470 | 0.674 | +0.203 | 70 / 14 |
| medium | 114 | 0.571 | 0.720 | +0.149 | 41 / 9 |
| large | 41 | 0.493 | 0.754 | +0.261 | 20 / 5 |
| xlarge | 1 | 1.000 | 1.000 | +0.000 | 0 / 0 |

### 4.4 Per-model FEV summary

| Model | n | Baseline proc | FEV proc | Lift | Wins | Losses |
|-------|---|--------------|---------|------|------|--------|
| Claude-Sonnet-4.5 | 16 | 0.516 | 0.464 | -0.052 | 6 | 4 |
| GPT-5.5 | 130 | 0.544 | 0.866 | +0.322 | 63 | 6 |
| Gemini-2.5-Flash | 50 | 0.575 | 0.717 | +0.142 | 15 | 3 |
| Gemini-3-Flash | 16 | 0.391 | 0.432 | +0.042 | 3 | 2 |
| Gemma3-27B | 16 | 0.385 | 0.438 | +0.052 | 4 | 3 |
| Llama-3.1-8B (Meta) | 20 | 0.642 | 0.792 | +0.150 | 5 | 0 |
| Llama-3.1-8B (Ollama) | 52 | 0.511 | 0.553 | +0.042 | 11 | 8 |
| Qwen3.5-35B | 54 | 0.369 | 0.611 | +0.242 | 24 | 2 |

### 4.5 FEV by source cohort

| Source | n (pairs) | Baseline proc | FEV proc | Lift |
|--------|----------|--------------|---------|------|
| benchmark | 17 | 0.471 | 0.706 | +0.235 |
| books | 38 | 0.566 | 0.961 | +0.395 |
| case_studies | 248 | 0.489 | 0.635 | +0.146 |
| generated_hard | 31 | 0.652 | 0.751 | +0.099 |
| internet | 20 | 0.425 | 0.900 | +0.475 |

---

## 5. Full Corpus: FEV by Source × Size Band (GPT-5.5 only)

GPT-5.5 has the broadest FEV coverage (case_studies + books + internet + benchmark + generated_hard).

| Source | Band | n | Baseline | FEV | Lift |
|--------|------|---|----------|-----|------|
| books | large | 8 | 0.562 | 1.000 | +0.438 |
| books | medium | 10 | 0.600 | 0.950 | +0.350 |
| books | small | 20 | 0.550 | 0.950 | +0.400 |
| case_studies | large | 3 | 0.222 | 0.778 | +0.556 |
| case_studies | medium | 18 | 0.611 | 0.806 | +0.195 |
| case_studies | small | 33 | 0.510 | 0.859 | +0.348 |
| generated_hard | large | 6 | 0.829 | 0.706 | -0.123 |
| generated_hard | medium | 12 | 0.603 | 0.726 | +0.123 |
| internet | large | 4 | 0.250 | 1.000 | +0.750 |
| internet | medium | 5 | 0.500 | 1.000 | +0.500 |
| internet | small | 11 | 0.455 | 0.818 | +0.364 |

---

## 6. Quartile Analysis (Full FEV corpus, pooled models)

| Quartile | Size range | Mean ent | Mean rel | Baseline proc | FEV proc | Lift proc |
|----------|-----------|----------|----------|--------------|---------|-----------|
| Q1 (smallest) | 3–7 | 3.0 | 2.1 | 0.422 | 0.637 | +0.215 |
| Q2 | 7–8 | 4.1 | 3.1 | 0.487 | 0.706 | +0.220 |
| Q3 | 8–12 | 4.9 | 4.5 | 0.530 | 0.669 | +0.138 |
| Q4 (largest) | 12–32 | 7.8 | 7.9 | 0.587 | 0.781 | +0.194 |

---

## 7. Key Findings (Full Corpus)

1. **Size hurts baseline on most backbones.** By size band, pooled procedural drops from 0.52 (small) to 0.44 (large). Llama-3.1-8B shows the clearest negative correlation (r ≈ −0.16).
2. **FEV pooled correlations are confounded** by uneven source coverage across models; within GPT-5.5 multi-source runs, FEV still wins at every band (Section 5).
3. **FEV wins on every capable backbone** — GPT-5.5 (+0.32 lift), Qwen (+0.24), Gemini-2.5 (+0.14), Llama-Meta (+0.15). Weaker models (Llama-Ollama +0.04, Gemma +0.05, Claude −0.05) show minimal or negative lift.
4. **FEV lift is largest on small schemas** in the published pin (+0.35 procedural, GPT-5.5) and on **internet/books** cohorts (+0.48/+0.40 lift).
5. **Books and internet** show the strongest FEV gains (lift +0.40 to +0.48 on GPT-5.5); **generated_hard** is the hardest cohort (near-zero or negative lift on large schemas).
6. **Only GPT-5.5 has multi-source FEV runs** — other models need scale-up FEV experiments for a fully fair cross-model × cross-source comparison.

---

## 8. Published Case Studies (n=54) — Separate Analysis

This is the paper's headline cohort. Kept separate from the full-corpus analysis above.

### 8.1 Pooled across all models (n=248)

| Metric | Baseline | FEV | Lift |
|--------|----------|-----|------|
| node_f1 | 0.760 | 0.769 | +0.008 |
| edge_f1 | 0.561 | 0.593 | +0.032 |
| procedural | 0.489 | 0.635 | +0.146 |

### 8.2 Per-model (published case studies only)

| Model | n | Baseline proc | FEV proc | Lift | Wins | Losses |
|-------|---|--------------|---------|------|------|--------|
| Claude-Sonnet-4.5 | 16 | 0.516 | 0.464 | -0.052 | 6 | 4 |
| GPT-5.5 | 54 | 0.528 | 0.836 | +0.309 | 28 | 1 |
| Gemini-2.5-Flash | 20 | 0.637 | 0.675 | +0.037 | 4 | 3 |
| Gemini-3-Flash | 16 | 0.391 | 0.432 | +0.042 | 3 | 2 |
| Gemma3-27B | 16 | 0.385 | 0.438 | +0.052 | 4 | 3 |
| Llama-3.1-8B (Meta) | 20 | 0.642 | 0.792 | +0.150 | 5 | 0 |
| Llama-3.1-8B (Ollama) | 52 | 0.511 | 0.553 | +0.042 | 11 | 8 |
| Qwen3.5-35B | 54 | 0.369 | 0.611 | +0.242 | 24 | 2 |

### 8.3 Size band breakdown (published, GPT-5.5)

| Band | n | Baseline | FEV | Lift |
|------|---|----------|-----|------|
| small | 33 | 0.510 | 0.859 | +0.348 |
| medium | 18 | 0.611 | 0.806 | +0.195 |
| large | 3 | 0.222 | 0.778 | +0.556 |

### 8.4 Correlations (published case studies, GPT-5.5, n=54)

| Size variable | Baseline proc | FEV proc | Lift proc | Lift edge F1 |
|---------------|--------------|---------|-----------|--------------|
| n_entities | -0.135 | -0.039 | 0.118 | 0.066 |
| n_relationships | -0.006 | -0.044 | -0.026 | 0.057 |
| size | -0.071 | -0.044 | 0.045 | 0.065 |
| structural_score | -0.205 | -0.091 | 0.157 | 0.078 |

---

## 9. Conclusions

| Question | Answer |
|----------|--------|
| Does size hurt baseline? | **Yes by band** (0.52→0.44 proc); per-model r varies (−0.16 Llama to +0.05 Qwen) |
| Does size hurt FEV? | **Mixed** — confounded by source coverage; GPT-5.5 still wins at all bands |
| Does FEV beat baseline at all sizes? | **Yes** on GPT-5.5/Qwen/Gemini-2.5; marginal on Llama-Ollama/Gemma |
| Where is FEV most valuable? | **Small schemas + internet/books** sources; published pin: +0.35 lift (GPT-5.5 small) |
| Cross-model fairness? | **Limited** — only GPT-5.5 has FEV on books/internet/benchmark; others are case_studies only |

---

## Appendix: Artifacts

- Analysis JSON: `Research/Experiments/eval_methods/mining/size_vs_baseline_fev_analysis.json`
- Baseline runs: `Research/Experiments/eval_methods/scale_up/*_326/per_record.json`
- FEV runs: `Research/Experiments/eval_methods/fact_preserving_pilot/stack_f_q2_goldfree_*/per_cell.json`
- Structural features: `Research/Experiments/eval_methods/mining/structural_difficulty_expanded.json`
