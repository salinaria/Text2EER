# Reports

Canonical narrative reports for the TTD / text-to-EERD project.

| File | Contents |
|------|----------|
| `Complete Report.md` | Main paper-format report (dataset, metrics, all results §5.1–5.23) |
| `FACT_PRESERVING_REWRITE_PILOT.md` | FEV / fact-inventory pipeline vs rewrite |
| `REVIEWER_FOLLOWUP.md` | Follow-up baselines, guards, cost, matching |
| `FOLLOWUP_STATUS.md` | Status board |
| `NOISE_MENU_ABLATION.md` | Register ablation — pilot + GPT n=37 confirm + cross-model |
| `CANONICALIZE_REWRITE.md` | Pre-extract technical rewrite intervention |
| `XLARGE_DECOMPOSITION.md` | Xlarge band: text vs model driver |
| `ERROR_CATEGORIES_REPORT.md` | Exact gold↔pred error categories |
| `ERROR_CATEGORIES_SEMANTIC_REPORT.md` | Exact vs semantic matching (×326) |
| `Q2_VERIFY_REFINE_REPORT.md` | Q2 verify-then-refine scale n=147 (+ prior full114) |
| `HUMAN_PARAPHRASE_REGEN.md` | Soft-recall paraphrase + extract re-check + exact/soft |
| `HARD_TEXT_GENERATION.md` | Graphviz hard gen + Challenge-1 text metrics |
| `TECH_VS_HUMAN_CHARTS.pdf` | Results charts (tech↔human · noise-menu · rewrite · Q2 scale · xlarge) |
| `SCALED_FREE_EXPERIMENTS.md` | Early scaled-free notes |
| `dumps/` | Large `gold_pred_errors*.txt` dumps |

## Dataset texts layout

```
Research/Dataset/texts/
  technical/{books,internet,benchmark,generated_hard}/*.txt
  human/{books,internet,benchmark,generated_hard}/*.txt
  human_ablation/{T1_indirection,…}/*.txt   # noise-menu texts
  canonicalized/noise_pilot/{condition}/*.txt  # rewrite outputs
```

Hard-text metric JSON: `Research/Experiments/eval_methods/generated_hard_text_metrics/`  
Dual soft+literal metrics (post paraphrase-v1): `eval_methods/dual_channel_text_metrics_v2/`  
Paired extract + exact/soft: `eval_methods/tech_vs_human_paraphrase_v1/`  
Noise-menu ablation: `eval_methods/noise_menu_ablation/`  
Canonicalize rewrite: `eval_methods/canonicalize_rewrite/`
