# Human paraphrase regeneration (v1)

## Goal

Separate **register/noise** from **completeness**:

- Human text = storytelling paraphrase of **existing technical** text
- Soft core-triple recall must stay near technical (coverage gate)
- Surface noise (lexical distance, channel θ, literal recall) may differ

## Pipeline

1. Soft triple matching — `eer/eval_methods/triple_extraction.py` (`mode=soft`)
2. Generator — `eer/human_paraphrase.py` (noise menu + repair loop)
3. Runner — `Codes/regenerate_human_paraphrase.py`
4. Metrics — `Codes/run_dual_text_metrics.py` → `dual_channel_text_metrics_v2/`
5. Extract re-check — `Codes/run_tech_vs_human_paraphrase_v1.py` → §5.19
6. Exact/soft on same diagrams — `exact_vs_soft_tech_human.json` → §5.20

```bash
cd Research/Codes
OPENROUTER_USE_CHEAP_TEXT=1 python3 regenerate_human_paraphrase.py --force
python3 run_dual_text_metrics.py
python3 run_tech_vs_human_paraphrase_v1.py --model all
python3 export_tech_vs_human_pdf.py
```

Backups of prior human texts: `Dataset/texts/human/_backup_pre_paraphrase/`

## Gate

Accept if soft core recall ≥ max(0.85 × tech_soft, tech_soft − 0.08) and ≥ 0.70.  
Else repair with missing-fact list (up to 3 attempts); keep best effort if still failing.

## Regen run (2026-07-22/23)

| | Count |
|--|------:|
| Attempted | 526 |
| Written | **525** |
| Gate PASS | 372 (71%) |
| Best-effort | 153 |
| Fail | 1 (`benchmark-spider_book_2` — missing technical text) |

## Dual metrics after regen (n=525 paired)

| Metric (mean) | Technical | Human | Δ (H−T) |
|---------------|----------:|------:|--------:|
| Soft core triple recall | **0.914** | **0.897** | **−0.017** |
| Literal core triple recall | 0.651 | 0.360 | −0.290 |
| Noise level θ | 0.303 | 0.459 | **+0.157** |
| Lexical distance | 0.146 | 0.249 | +0.103 |
| Under-description (literal Gricean) | 0.383 | 0.586 | +0.203 |
| Words | 259 | 383 | — |

**`soft_parity_ok = true`** (|Δ soft| ≤ 0.08).

### By source

| Source | Soft tech / human | Literal tech / human | Noise tech / human |
|--------|------------------:|---------------------:|-------------------:|
| Books (48) | 0.920 / 0.904 | 0.791 / 0.549 | 0.164 / 0.300 |
| Internet (100) | 0.898 / 0.909 | 0.713 / 0.477 | 0.216 / 0.332 |
| Benchmark (178) | 0.881 / 0.922 | 0.503 / 0.240 | 0.384 / 0.539 |
| Graphviz hard (199) | 0.951 / 0.866 | 0.718 / 0.364 | 0.307 / 0.490 |

## Extract re-check on paraphrase-v1 (same cohorts) ✅

Soft parity **did not** close the structure gap — it **widened**. Procedural stayed flat.

| Model | n | Δ node | Δ edge | Δ procedural |
|-------|--:|-------:|-------:|-------------:|
| Llama | 32 | **−0.242** | **−0.354** | **0.000** |
| Gemini | 13 | −0.148 | −0.245 | **0.000** |
| GPT-5.3 | 37 | **−0.202** | **−0.226** | −0.041 |

Pre-v1 → post: e.g. GPT Δ node −0.123 → **−0.202**.

## Exact vs soft on the same diagrams ✅

| Model | n | Exact F1 T/H | Δ exact | Soft F1 T/H | Δ soft |
|-------|--:|-------------:|--------:|------------:|-------:|
| Llama | 32 | 0.383 / 0.176 | −0.207 | 0.582 / 0.407 | −0.176 |
| Gemini | 13 | 0.527 / 0.286 | −0.241 | 0.746 / 0.557 | −0.189 |
| GPT | 37 | 0.448 / 0.265 | −0.183 | 0.717 / 0.568 | −0.149 |

Soft lifts both channels; tech still leads under both matchers.

### Reading

- Soft recall is matched across channels — human keeps facts recoverable.
- Soft parity ≠ extractability: storytelling register still taxes structure.
- Exact/soft diagram scoring confirms the gap is not rename-only.

Artifacts: `dual_channel_text_metrics_v2/`, `tech_vs_human_paraphrase_v1/`, `noise_menu_ablation/`, [`TECH_VS_HUMAN_CHARTS.pdf`](TECH_VS_HUMAN_CHARTS.pdf), Complete Report §5.17–5.21.
