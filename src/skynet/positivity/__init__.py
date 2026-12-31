"""Positivity core: strictly non-negative corrective token-span training and zero-bloat merging."""

from skynet.positivity.span_masking import (
    SpanAlignmentResult,
    TrainingSequence,
    build_training_sequence,
    compute_corrective_span_weights,
    format_span_diff_preview,
)

__all__ = [
    "SpanAlignmentResult",
    "TrainingSequence",
    "build_training_sequence",
    "compute_corrective_span_weights",
    "format_span_diff_preview",
]
