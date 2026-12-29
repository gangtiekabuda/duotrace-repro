"""Dual-view semantic and structural feature extraction (Section 4.2)."""

from duotrace.features.dual_view import (
    DualViewFeatureExtractor,
    HashSemanticBackend,
    HuggingFaceSemanticBackend,
    TrajectoryFeatures,
    apply_partial_semantic_mask,
)

__all__ = [
    "DualViewFeatureExtractor",
    "HashSemanticBackend",
    "HuggingFaceSemanticBackend",
    "TrajectoryFeatures",
    "apply_partial_semantic_mask",
]
