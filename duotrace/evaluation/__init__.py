"""Evaluation metrics for Failure Attribution (Section 5.1 & Section 5.7)."""

from duotrace.evaluation.metrics import (
    AttributionMetricsReport,
    compute_ndcg_at_k,
    compute_recall_at_ratio,
    evaluate_predictions,
    weighted_who_and_when_overall,
)

__all__ = [
    "AttributionMetricsReport",
    "compute_ndcg_at_k",
    "compute_recall_at_ratio",
    "evaluate_predictions",
    "weighted_who_and_when_overall",
]
