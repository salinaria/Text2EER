# RSchema (external; not in TTD scoring)

Source: Wang et al., Text2Schema / SchemaAgent (`arXiv:2503.23886`).
GitHub: https://github.com/hnuGraph/LLM4DBdesign (`datasets/RSchema`).

Copied files:
- `annotation.jsonl` — requirement text (`question`) + logical schema gold (`answer`: tables, attributes, PK, FK).
- `annotation_ddl.jsonl` — same pairs with DDL-oriented gold.

Construction (from the paper, §3): mixed, not a single independently authored published-requirements slice.
1. LLM-generated requirement text from existing DDL.
2. LLM-crafted industry scenario pairs.
3. Crawled theses, exams, ER diagrams, and blogs, then refined by annotators.

The paper reports 381 reviewed samples; this dump has 518 jsonl rows (includes pre-review extras). Gold is **3NF logical tables**, not TTD EER IR. Do **not** mix into the 54-case published pin or the 917 graph-derived wording control. A table-as-entity projection (FKs as N:1 binaries; junction tables kept) is written by `convert_external_schemas.py` to `../converted_ttd_ir/rschema.jsonl`. Score node/edge F1 only; this is not a 3NF bake-off.
