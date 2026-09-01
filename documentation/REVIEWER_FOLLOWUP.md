# Reviewer follow-up experiments (TTD changes)

Results live under `Research/Experiments/eval_methods/reviewer_followup/`.

| Experiment | Path | n | Status |
|------------|------|---|--------|
| Matching robustness | `matching_robustness/` | 54 | Complete (offline) |
| Guard + expanded rules | `guard_and_rules/` | 54 | Complete (offline) |
| Rule families (pooled) | `rule_families/` | 75 | Complete (offline) |
| Cost/latency | `cost_latency/` | 8 | Complete |
| Self-audit ablation | `self_audit_ablation/fev_audit_ablation_cs54_openai_gpt-5.5/` | 52 | Complete (2 JSON parse fails) |
| SchemaAgent baseline | `schemaagent/schemaagent_cs54_openai_gpt-5.5/` | 54 | Complete |

## Key takeaways

- **Inventory guard** (gold-free): 30/54 accept; node/edge 0.833/0.624 vs gold-guard 0.842/0.647 vs none 0.827/0.608.
- **Hungarian matching**: FEV exact Δ +0.064/+0.070; soft-node Δ ≈ +0.043 under greedy and Hungarian.
- **Expanded rules**: FEV lifts PK/M:N/weak strongly; ISA/n-ary improve; MV/composite sparse.
- **Self-audit** (n=52): removing audit hurts (Δ node −0.026, edge −0.023, proc −0.030).
- **SchemaAgent** (n=54): Raw 0.778/0.577/0.528; SchemaAgent 0.730/0.459/0.691; FEV 0.842/0.647/0.836.
- **Cost**: Raw $0.041 / VTR $0.061 / FEV $0.076 mean per record (est. 54-case $2.20 / $3.28 / $4.08).

Paper: [`AuthorKit27/AnonymousSubmission2027.tex`](../AuthorKit27/AnonymousSubmission2027.tex).
