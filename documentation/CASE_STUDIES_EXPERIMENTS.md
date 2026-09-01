# Case studies experiments (real-world published texts)

Updated: 2026-08-03 (full extract + Q2 for four models)

## Extraction (n=54)

| Model | Node F1 | Edge F1 | Procedural | Query support |
|---|---:|---:|---:|---:|
| free | 0.8065 | 0.5835 | 0.5000 | 0.5969 |
| llama | 0.7366 | 0.4692 | 0.4660 | 0.6595 |
| gemini | 0.7687 | 0.5808 | 0.5401 | 0.6644 |
| qwen | 0.7978 | 0.5625 | 0.5895 | 0.5742 |
| gpt | 0.7782 | 0.5929 | 0.4414 | 0.6168 |

## Q2 verify-then-refine (n=54, always-refine)

| Model | Proc base → refined | Δ proc | Node base → refined | Δ node | Proc up/same/down |
|---|---:|---:|---:|---:|---:|
| Llama | 0.429 → 0.568 | +0.139 | 0.709 → 0.732 | +0.023 | 22 / 28 / 4 |
| Gemini | 0.540 → 0.852 | +0.312 | 0.769 → 0.807 | +0.039 | 27 / 26 / 1 |
| Qwen | 0.590 → 0.920 | +0.330 | 0.798 → 0.825 | +0.027 | 29 / 25 / 0 |
| GPT-5.3 | 0.441 → 0.867 | +0.426 | 0.778 → 0.796 | +0.018 | 37 / 16 / 1 |
| Gemini scale n=147 (ref) | 0.548 → 0.938 | +0.390 | 0.894 → 0.899 | +0.005 | 78 / 69 / 0 |

Paper: `tab:casestudies_q2`, `fig:casestudies_q2`, `fig:casestudies_q2cmp`  
Charts: `Reports/CASE_STUDIES_CHARTS.pdf` · `AuthorKit27/Figures/case_studies_*`  
Numbers: `Reports/case_studies_q2_all.json`
