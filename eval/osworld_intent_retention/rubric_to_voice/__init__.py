"""Public API for Rubric-to-Voice Compile and Evaluate."""

from ._version import MINIMUM_PYTHON, SCHEMA_VERSION, VERSION as __version__

from .compiler import finalize_bundle, freeze_bundle, prepare_compile, verify_frozen_bundle
from .errors import ValidationError
from .score_model import evaluate_score_model, evaluate_score_model_interval
from .shapley import exact_shapley, exact_shapley_score_model
from .staging import assemble_stage_artifact, compose_stage_input, stamp_stage_task
from .validation import load_compile_sources, precheck_compile_sources, validate_compile_inputs
from .evaluator import assemble_evaluation, prepare_evaluation, publish_attempt, render_report, score_evaluation, stamp_judgment, verify_evaluation_attempt
from .equivalence import compare_typed, decode_spoken_symbols, policy_descriptor
from .batch import aggregate_batch, batch_status, prepare_batch, record_batch_attempt, verify_batch_output, verify_batch_plan
from .setup import prepare_osworld_benchmark

__all__ = [
    "MINIMUM_PYTHON",
    "ValidationError",
    "assemble_stage_artifact",
    "compose_stage_input",
    "evaluate_score_model",
    "evaluate_score_model_interval",
    "exact_shapley",
    "exact_shapley_score_model",
    "finalize_bundle",
    "freeze_bundle",
    "load_compile_sources",
    "precheck_compile_sources",
    "prepare_compile",
    "stamp_stage_task",
    "verify_frozen_bundle",
    "validate_compile_inputs",
    "assemble_evaluation", "prepare_evaluation", "publish_attempt", "render_report",
    "score_evaluation", "stamp_judgment", "verify_evaluation_attempt",
    "compare_typed", "decode_spoken_symbols", "policy_descriptor",
    "aggregate_batch", "batch_status", "prepare_batch", "record_batch_attempt",
    "verify_batch_output", "verify_batch_plan",
    "prepare_osworld_benchmark",
]
