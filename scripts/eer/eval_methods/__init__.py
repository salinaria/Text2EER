"""
Multi-method evaluation suite for Text↔Diagram quality.

Covers Challenge 1 (text quality from diagrams), Challenge 2 (diagram quality
from text), and framing/novelty methods (rate-distortion, self-consistency,
Gricean, declarative/procedural, signaling-game stub).
"""

from .suite import METHOD_REGISTRY, EvalContext, run_all_methods, run_method
from .whitelist import STRUCTURAL_WHITELIST, is_whitelisted_fact

__all__ = [
    "METHOD_REGISTRY",
    "EvalContext",
    "run_all_methods",
    "run_method",
    "STRUCTURAL_WHITELIST",
    "is_whitelisted_fact",
]
