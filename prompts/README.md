# TTD Prompt Catalog

Standalone copies of all LLM system/user prompts used in the TTD toolkit.
Canonical definitions live in the Python modules under `scripts/`; re-run
`python3 extract_prompts.py` after editing prompts to refresh this folder.

## Index

- [extractor — EXTRACTOR_JSON_FORMAT](extractor.md#extractor_json_format)
- [extractor — EXTRACTOR_SYSTEM](extractor.md#extractor_system)
- [extractor — EXTRACTOR_USER_TEMPLATE](extractor.md#extractor_user_template)
- [baseline — BASELINE_SYSTEM](baseline.md#baseline_system)
- [fact_preserving_pipeline — INVENTORY_SYSTEM](fact_preserving_pipeline.md#inventory_system)
- [fact_preserving_pipeline — AUDIT_SYSTEM](fact_preserving_pipeline.md#audit_system)
- [fact_preserving_pipeline — REWRITE_FROM_INV_SYSTEM](fact_preserving_pipeline.md#rewrite_from_inv_system)
- [fact_preserving_pipeline — REPAIR_REWRITE_SYSTEM](fact_preserving_pipeline.md#repair_rewrite_system)
- [canonicalize_text — SYSTEM_CANONICAL](canonicalize_text.md#system_canonical)
- [canonicalize_text — SYSTEM_STRICT](canonicalize_text.md#system_strict)
- [canonicalize_text — FACT_EXTRACT_SYSTEM](canonicalize_text.md#fact_extract_system)
- [canonicalize_text — FACT_EXTRACT_SYSTEM_STRICT](canonicalize_text.md#fact_extract_system_strict)
- [canonicalize_text — REWRITE_FROM_FACTS_SYSTEM](canonicalize_text.md#rewrite_from_facts_system)
- [canonicalize_text — REWRITE_FROM_FACTS_SYSTEM_STRICT](canonicalize_text.md#rewrite_from_facts_system_strict)
- [llm_judge — JUDGE_SYSTEM](llm_judge.md#judge_system)
- [human_paraphrase — SYSTEM_STORYTELLER](human_paraphrase.md#system_storyteller)
- [human_paraphrase — STYLE_RULES](human_paraphrase.md#style_rules)
- [human_text_generator — HUMAN_VOICE_PROMPTS](human_text_generator.md#human_voice_prompts)
- [human_text_generator — HUMAN_STYLE_RULES](human_text_generator.md#human_style_rules)
- [llm_text_generator — REGISTER_PROMPTS](llm_text_generator.md#register_prompts)
- [run_schemaagent_baseline — MANAGER_SYSTEM](run_schemaagent_baseline.md#manager_system)
- [run_schemaagent_baseline — CONCEPTUAL_SYSTEM](run_schemaagent_baseline.md#conceptual_system)
- [run_schemaagent_baseline — REVIEWER_SYSTEM](run_schemaagent_baseline.md#reviewer_system)
- [run_stage1_grounding — JUDGE_SYSTEM](run_stage1_grounding.md#judge_system)

## Annotation prompts

Per-item annotation questions are in `Dataset/annotation/items.json` under each record's `"prompt"` field.
