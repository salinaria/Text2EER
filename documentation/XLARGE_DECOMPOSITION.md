# Xlarge-band decomposition (Step 4)

**Status:** ✅ offline analysis (no new API)  
**Script:** `Codes/analyze_xlarge_decomposition.py`  
**Artifacts:** `Experiments/eval_methods/xlarge_decomposition/`

## Question

Is the ×326 **xlarge** (size ≥ 30) collapse text-driven (under-description), model-driven (capacity), or both?

## Method

Split existing Gemini / Qwen / GPT ×326 per_record rows by band and by high-text
(`core_triple_recall ≥ 0.85`). Compare node / edge / pred-fid / procedural.

## Results (summary)

| Model | large n | xlarge n | xlarge∩high-text n | Δ node (xlarge−large) | Δ node (xlarge∩hi − large) |
|-------|--------:|---------:|-------------------:|----------------------:|---------------------------:|
| Gemini | 66 | 11 | **1** | −0.107 | **+0.187** |
| Qwen | 66 | 10 | **1** | −0.094 | **+0.188** |
| GPT | 65 | 11 | **1** | −0.076 | **+0.196** |

Across models, **10/11 xlarge IDs are low-text**. The single high-text xlarge ID
recovers to **node F1 = 1.0** (above large-band means). Low-text xlarge carries the
collapse (node ~0.68–0.70; pred-fid ~0.05–0.06).

## Reading

- Primary driver of the reported xlarge stress band is **text incompleteness**
  (axis 1), not a unique model failure mode at size ≥ 30.
- **Caveat:** n_high-text in xlarge = 1 — do not over-claim capacity recovery;
  need more complete large-schema texts before a strong model-capacity claim.
- Pred-fid on that one high-text xlarge still varies by model (Gemini 0.29 /
  Qwen 0.72 / GPT 0.83) — residual reconstruction hardness may remain even when
  nodes match.

## Implication

Prefer **completeness interventions on large schemas** (better technical texts /
coverage gate) before exotic xlarge-only model fixes. Aligns with Q1 axis-1
under-description story.
