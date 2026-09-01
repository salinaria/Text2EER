"""
Text-to-EERD v2: Noisy-channel decoding of latent schema graphs.

Core modules:
  channel          — measured θ parameters (explicitness, lexical, scatter)
  text_pool        — forward channel: generate text pool, measure post-hoc
  nli_scorer       — fact-level explicitness via NLI
  constrained_decode — WF(G)-constrained MAP inference
  prior            — learned log P(G)
  audit            — human-text tier audit
"""

from .ir import EERGraph, to_dict, from_dict
from .schema_convert import detect_format, to_canonical
from .normalize import normalize_ground_truth
from .validator import validate_eer, ValidationReport
from .canonicalize import LabelCanonicalizer
from .facts import extract_facts, fact_precision_recall_f1, faithfulness_against_text
from .evaluator import evaluate_prediction, evaluate_batch, degradation_curve
from .dataset import UnifiedDataset, DatasetRecord
from .source_names import display_name as source_display_name
from .text_generator import generate_text, ComplexityProfile
from .text_pool import generate_text_pool, TextPool, TextCandidate
from .channel import ChannelParams, measure_channel, log_likelihood_proxy
from .nli_scorer import measure_explicitness
from .lexical import measure_lexical_distance
from .discourse import measure_discourse_scatter
from .style_exemplars import StyleExemplarBank
from .style_verify import score_style
from .prior import SchemaPrior
from .constrained_decode import map_decode, MAPResult, wf_predicate
from .human_text_generator import generate_human_text_llm
from .rag_store import RagStore
from .llm_text_generator import generate_text_llm, generate_text_pool_llm, graph_to_prompt_facts
from .pipeline import (
    canonicalize_and_validate,
    run_full_pipeline,
    run_baseline_pipeline,
    PipelineResult,
    FullPipelineResult,
)
from .extractor import extract_from_text, ExtractorResult
from .baseline import run_baseline, BaselineResult
from .ir_adapter import to_conceptual_json
from .render import render_to_file, render_chen_png, render_crows_foot_dot
from .discriminator import HumanStyleDiscriminator, extract_features
from .splits import build_splits, load_splits, filter_by_split, assign_split
from .eval_methods import (
    METHOD_REGISTRY,
    EvalContext,
    run_all_methods,
    run_method,
)

__all__ = [
    "EERGraph", "to_dict", "from_dict",
    "detect_format", "to_canonical", "normalize_ground_truth",
    "validate_eer", "ValidationReport", "wf_predicate",
    "LabelCanonicalizer",
    "extract_facts", "fact_precision_recall_f1", "faithfulness_against_text",
    "evaluate_prediction", "evaluate_batch", "degradation_curve",
    "UnifiedDataset", "DatasetRecord", "source_display_name",
    "generate_text", "ComplexityProfile",
    "generate_text_pool", "TextPool", "TextCandidate",
    "ChannelParams", "measure_channel", "log_likelihood_proxy",
    "measure_explicitness", "measure_lexical_distance", "measure_discourse_scatter",
    "StyleExemplarBank", "score_style",
    "RagStore", "generate_text_llm", "generate_text_pool_llm", "graph_to_prompt_facts",
    "generate_human_text_llm",
    "SchemaPrior", "map_decode", "MAPResult",
    "audit_corpus", "save_audit", "AuditResult",
    "canonicalize_and_validate", "run_full_pipeline", "run_baseline_pipeline",
    "PipelineResult", "FullPipelineResult",
    "extract_from_text", "ExtractorResult",
    "run_baseline", "BaselineResult",
    "to_conceptual_json", "render_to_file",
    "HumanStyleDiscriminator", "extract_features",
    "build_splits", "load_splits", "filter_by_split",
    "METHOD_REGISTRY", "EvalContext", "run_all_methods", "run_method",
]
