# Case studies text metrics vs technical & layman

Published real-world requirement texts (`case_studies`) scored with the same
offline dual-channel suite used for technical vs human texts
(`run_dual_text_metrics.py` / `score_channel`).

Baseline technical & layman numbers are pooled from existing
`dual_channel_text_metrics_v2` per-record files for **books + internet**
(synthetic-on-real-graph technical briefs vs layperson paraphrases).

- Source downloads: **34** ok / **0** failed (see `Dataset/case_studies/downloads/download_log.json`)
- Case studies scored: **54**
- Artifacts: `Research/Experiments/eval_methods/case_studies_text_metrics/`

## Aggregate comparison

| Metric | Technical (books+internet) | Layman (books+internet) | Case studies (published) | Δ vs tech | Δ vs layman |
|---|---:|---:|---:|---:|---:|
| n | 148 | 148 | 54 | — | — |
| n_words | 238.4662 | 372.6149 | 299.3889 | 60.9227 | -73.2260 |
| core_triple_recall_literal | 0.7382 | 0.5000 | 0.5414 | -0.1968 | 0.0414 |
| core_triple_recall_soft | 0.9049 | 0.9075 | 0.9019 | -0.0030 | -0.0056 |
| nli_coverage | 0.7622 | 0.6051 | 0.6288 | -0.1334 | 0.0237 |
| under_description | 0.2219 | 0.3738 | 0.3909 | 0.1690 | 0.0171 |
| quantity_score | 0.5235 | 0.3244 | 0.3257 | -0.1978 | 0.0013 |
| explicitness_rate | 0.7622 | 0.6051 | 0.6288 | -0.1334 | 0.0237 |
| lexical_distance | 0.1057 | 0.1592 | 0.1791 | 0.0734 | 0.0199 |
| noise_level | 0.1989 | 0.3219 | 0.2882 | 0.0893 | -0.0337 |

## Notes

- Case-study texts are **verbatim published** narratives (not LLM-generated).
  For these records, technical/human on-disk files currently hold the same
  published text; metrics above use that published channel once.
- Soft triple recall near technical / above layman means the published wording
  still covers gold facts under soft matching; literal recall and explicitness
  show how schema-like the wording is vs project briefs / lay paraphrases.
- Negative Δ vs tech on explicitness / literal recall is expected for textbook
  prose and tutorial entity descriptions that are less label-explicit than
  generated technical briefs.

## Per-source baseline (reference)

Books/internet means are also kept separately in
`dual_channel_text_metrics_v2/summary.json`.

