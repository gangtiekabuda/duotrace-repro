"""Evaluation Metrics for DUOTRACE (Section 5.1 & Section 5.7).

Implements:
- Agent Accuracy & Step Accuracy (%)
- Who&When Weighted Overall Accuracy (weights 58/184 Handcraft, 126/184 Automated)
- Candidate Selection Root-Cause Recall R@20% (before local context expansion, Table 2 & Fig. 5)
- Multi-Cause Candidate Ranking nDCG@5 (Section 5.7 Table 7, MP-Bench)
- Token Consumption & Inference Latency Reduction (%) (Section 5.4 Fig. 4)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from duotrace.attribution.filter import compute_budget_k
from duotrace.attribution.judges import AttributionPrediction
from duotrace.attribution.scorer import TrajectoryScoreResult
from duotrace.data.trajectory import Trajectory


@dataclass
class AttributionMetricsReport:
    num_instances: int
    agent_accuracy: float   # percentage in [0, 100]
    step_accuracy: float    # percentage in [0, 100]
    total_tokens: int
    total_latency_sec: float


def compute_recall_at_ratio(
    trajectories: list[Trajectory],
    score_results: list[TrajectoryScoreResult],
    ratio: float = 0.20,
) -> float:
    """Compute R@20% (%): fraction of instances whose annotated root cause is in top 20% ranked nodes.

    Evaluated strictly BEFORE local parent/child context expansion (Section 5.1 line 396 & Fig. 5).
    """
    hits = 0
    total = 0
    for traj, res in zip(trajectories, score_results):
        if traj.failure_step_id is None:
            continue
        ranked_orig = res.ranked_orig_node_ids()
        if not ranked_orig:
            continue
        k = compute_budget_k(len(ranked_orig), ratio=ratio)
        top_k_ids = set(ranked_orig[:k])
        if str(traj.failure_step_id) in top_k_ids:
            hits += 1
        total += 1
    if total == 0:
        return 0.0
    return 100.0 * (hits / total)


def evaluate_predictions(
    trajectories: list[Trajectory],
    predictions: list[AttributionPrediction],
) -> AttributionMetricsReport:
    """Compute Agent Accuracy (%), Step Accuracy (%), total tokens, and total latency."""
    pred_map = {p.trajectory_id: p for p in predictions}
    agent_hits = 0
    step_hits = 0
    counted = 0
    total_tokens = 0
    total_latency = 0.0

    for traj in trajectories:
        pred = pred_map.get(traj.trajectory_id)
        if pred is None:
            continue
        counted += 1
        total_tokens += pred.prompt_tokens + pred.completion_tokens
        total_latency += pred.latency_sec

        if traj.failure_agent and pred.predicted_agent.strip().lower() == traj.failure_agent.strip().lower():
            agent_hits += 1
        if traj.failure_step_id is not None and str(pred.predicted_step_id).strip() == str(traj.failure_step_id).strip():
            step_hits += 1

    if counted == 0:
        return AttributionMetricsReport(0, 0.0, 0.0, 0, 0.0)

    return AttributionMetricsReport(
        num_instances=counted,
        agent_accuracy=100.0 * agent_hits / counted,
        step_accuracy=100.0 * step_hits / counted,
        total_tokens=total_tokens,
        total_latency_sec=total_latency,
    )


def weighted_who_and_when_overall(
    handcraft_acc: float,
    automated_acc: float,
    handcraft_weight: float = 58.0 / 184.0,
    automated_weight: float = 126.0 / 184.0,
) -> float:
    """Weighted average accuracy matching Section 5.1 line 394 (58/184 and 126/184)."""
    total_w = handcraft_weight + automated_weight
    return (handcraft_acc * handcraft_weight + automated_acc * automated_weight) / max(total_w, 1e-9)


def compute_ndcg_at_k(
    ranked_step_ids: list[str],
    relevance_map: dict[str, float],
    k: int = 5,
) -> float:
    """Compute nDCG@k for multi-cause candidate ranking (Section 5.7 Table 7, MP-Bench)."""
    if not relevance_map or k <= 0:
        return 0.0

    dcg = 0.0
    for rank_idx, step_id in enumerate(ranked_step_ids[:k]):
        rel = float(relevance_map.get(step_id, 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(rank_idx + 2.0)

    ideal_rels = sorted((float(v) for v in relevance_map.values() if v > 0.0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(ideal_rels))
    return float(dcg / idcg) if idcg > 0 else 0.0
