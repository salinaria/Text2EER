# ScribbleDB (external; not in TTD scoring)

Source: Mitra and Sanghi, SynthAI '26, *Generating Databases from Natural Language Specification*.
GitHub: https://github.com/Aviroop07/Autonomous-Data-Architect

Copied files (NL + schema gold only; **no** TPC/IMDB/MIMIC row dumps):
- `benchmark/{imdb,tpch,tpcds,mimiciv}/ground_truth.jsonl` — 6 rows each (`nl_description` + `ground_truth_schema` tables/PKs/FKs). Levels: noob / intermediate / expert.
- `handcrafted/cases.jsonl` — 150 cases with the same NL+schema pair plus distributions/constraints.

NL is LLM-converted from **existing** schema documentation (schema-first, not greenfield requirements). Gold uses physical catalog names (`TITLE_BASIC`, TPC identifiers). Do **not** mix into the 54-case published pin. Projected TTD IR lives in `converted_ttd_ir/scribbledb.jsonl` after `convert_external_schemas.py`.
