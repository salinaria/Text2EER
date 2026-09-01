# Status — 2026-08-01

## Sequencing — done

| Step | Status | Key number |
|------|--------|------------|
| 1. Noise-menu confirm (GPT n=37) | ✅ | T2 −0.176 · T4 −0.172 · T5 −0.117 |
| 1b. Cross Gemini / Llama n=12 | ✅ | Same rank T2≳T4≫T5 |
| 2. Canonicalization rewrite | ✅ | High-cost Δ(rew−raw) **+0.27–0.29** node |
| 3. Q2 full n=114 (prior) | ✅ | Δ proc **+0.303** · Δ node **−0.047** |
| 3b. Q2 scale n=147 | ✅ | Δ proc **+0.390** · Δ node **+0.005** · 0 worse |
| 4. Xlarge decomposition | ✅ | ~10/11 xlarge low-text; hi-text node=1.0 |
| 5. Hard-quarter baseline extract | ✅ | 49/49 Gemini |
| 6. Semantic annotation pack | ✅ | 139 samples · 960 items → `annotation/` |

## Report index

| File | Role |
|------|------|
| [`Complete Report.md`](Complete%20Report.md) | Main paper (§5.15, §5.21–5.23) |
| [`NOISE_MENU_ABLATION.md`](NOISE_MENU_ABLATION.md) | Pilot + confirm + cross |
| [`CANONICALIZE_REWRITE.md`](CANONICALIZE_REWRITE.md) | Rewrite intervention |
| [`Q2_VERIFY_REFINE_REPORT.md`](Q2_VERIFY_REFINE_REPORT.md) | Scale n=147 + prior cohorts |
| [`XLARGE_DECOMPOSITION.md`](XLARGE_DECOMPOSITION.md) | Band × high-text split |
| [`TECH_VS_HUMAN_CHARTS.pdf`](TECH_VS_HUMAN_CHARTS.pdf) | Charts (incl. Q2 scale) |
| [`FOLLOWUP_STATUS.md`](FOLLOWUP_STATUS.md) | This board |

## Next

1. Rewrite replicate on paraphrase-v1 (GPT n=37).  
2. Q2 GPT/Qwen replicate · accept-if-node-preserved on Spider.  
3. Human IAA on `annotation/` pack.  
4. Completeness dose–response · human-authored specs.
