"""Context-Preserving Candidate Filtering and Baselines (Section 3.1, 4.4 & 5.3).

DUOTRACE selects K = ceil(0.2 * N) candidate nodes ranked by R(v_i), expands each
candidate with its direct parent pi(v_i) and direct children C(v_i), deduplicates
overlapping context, and preserves original contents, node IDs, execution order,
and retained invocation edges.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from duotrace.attribution.scorer import TrajectoryScoreResult
from duotrace.config import AttributionConfig
from duotrace.data.trajectory import StepNode, Trajectory


FAILURE_KEYWORDS = (
    "error",
    "failed",
    "failure",
    "invalid",
    "exception",
    "traceback",
    "timeout",
    "null",
    "corrupted",
    "mismatch",
    "hallucination",
    "not found",
)


@dataclass
class FilteredEvidence:
    """Focused trajectory evidence V_sub <= V prepared for downstream LLM judges."""

    trajectory_id: str
    query: str
    candidate_node_ids: list[str]      # Top-K primary suspect node IDs before expansion
    candidate_orig_ids: list[str]      # Corresponding original step IDs
    retained_nodes: list[StepNode]     # Deduplicated V_sub ordered by exec_order
    retained_edges: list[tuple[str, str]]
    node_scores: dict[str, float]
    total_nodes_original: int
    original_tokens: float
    filtered_tokens: float

    @property
    def token_reduction_ratio(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.filtered_tokens / self.original_tokens))

    def format_for_llm(self, include_suspect_tags: bool = True) -> str:
        """Render retained evidence preserving node IDs, order, original contents, and edges."""
        cand_set = set(self.candidate_node_ids)
        lines = [
            f"Task Query: {self.query}",
            f"Retained Execution Evidence ({len(self.retained_nodes)} of {self.total_nodes_original} steps):",
        ]
        if self.retained_edges:
            edge_str = ", ".join(f"{u} -> {v}" for u, v in self.retained_edges)
            lines.append(f"Retained Invocation Dependencies: {edge_str}")
        lines.append("")

        for node in self.retained_nodes:
            step_label = node.orig_node_id or node.node_id
            tag = ""
            if include_suspect_tags:
                tag = " [SUSPECT CANDIDATE]" if node.node_id in cand_set else " [LOCAL CONTEXT]"
            lines.append(
                f"[Step ID: {step_label} | Order: {node.exec_order} | "
                f"Agent: {node.agent} | Operator: {node.operator}]{tag}\n"
                f"Content: {node.content}"
            )
            lines.append("-" * 60)
        return "\n".join(lines)


def _expand_and_build_evidence(
    tree: Trajectory,
    selected_indices: list[int],
    score_map: dict[str, float],
    expand_context: bool = True,
) -> FilteredEvidence:
    parents = tree.parent_indices()
    children = tree.children_indices()

    retained_idx_set: set[int] = set()
    for idx in selected_indices:
        retained_idx_set.add(idx)
        if expand_context:
            if parents[idx] != -1:
                retained_idx_set.add(parents[idx])
            for ch in children[idx]:
                retained_idx_set.add(ch)

    # Preserve original execution order and deduplicate overlapping context
    retained_sorted_indices = sorted(
        retained_idx_set,
        key=lambda i: (tree.nodes[i].exec_order, i),
    )
    retained_nodes = [
        n
        for i in retained_sorted_indices
        if (n := tree.nodes[i]).orig_node_id != "__virtual_root__"
    ]
    retained_id_set = {n.node_id for n in retained_nodes}
    retained_edges = [
        (u, v) for u, v in tree.edges if u in retained_id_set and v in retained_id_set
    ]

    candidate_node_ids = [
        tree.nodes[i].node_id
        for i in selected_indices
        if tree.nodes[i].orig_node_id != "__virtual_root__"
    ]
    candidate_orig_ids: list[str] = []
    for i in selected_indices:
        oid = tree.nodes[i].orig_node_id or tree.nodes[i].node_id
        if oid != "__virtual_root__" and oid not in candidate_orig_ids:
            candidate_orig_ids.append(oid)

    orig_tokens = float(sum(n.token_count or 1.0 for n in tree.nodes if n.orig_node_id != "__virtual_root__"))
    filt_tokens = float(sum(n.token_count or 1.0 for n in retained_nodes))

    return FilteredEvidence(
        trajectory_id=tree.trajectory_id,
        query=tree.query,
        candidate_node_ids=candidate_node_ids,
        candidate_orig_ids=candidate_orig_ids,
        retained_nodes=retained_nodes,
        retained_edges=retained_edges,
        node_scores=score_map,
        total_nodes_original=sum(1 for n in tree.nodes if n.orig_node_id != "__virtual_root__"),
        original_tokens=orig_tokens,
        filtered_tokens=filt_tokens,
    )


def compute_budget_k(num_nodes: int, ratio: float = 0.20) -> int:
    """K = ceil(ratio * N), clamped to [1, N] (Section 3.1 line 222)."""
    if num_nodes <= 0:
        return 0
    return max(1, min(num_nodes, int(math.ceil(ratio * num_nodes))))


def _eligible_indices(tree: Trajectory) -> list[int]:
    return [
        i
        for i, n in enumerate(tree.nodes)
        if n.orig_node_id != "__virtual_root__"
        and not bool(n.metadata.get("is_human_prompt", False))
    ]


class DuoTraceFilter:
    """DUOTRACE anomaly-ranked candidate filter with local parent/child context expansion."""

    def __init__(self, config: AttributionConfig | None = None) -> None:
        self.config = config or AttributionConfig()

    def filter(self, trajectory: Trajectory, scores: TrajectoryScoreResult) -> FilteredEvidence:
        tree = trajectory.ensure_tree()
        valid_indices = _eligible_indices(tree)
        k = compute_budget_k(len(valid_indices), self.config.candidate_ratio)
        ranked = sorted(
            valid_indices,
            key=lambda i: (-float(scores.ranking_scores_r[i]), tree.nodes[i].exec_order),
        )
        selected = ranked[:k]
        return _expand_and_build_evidence(
            tree=tree,
            selected_indices=selected,
            score_map=scores.score_map(),
            expand_context=self.config.expand_context,
        )


class RandomCandidateFilter:
    """Baseline 1 (Section 5.3): Uniform random sampling of K candidate nodes."""

    def __init__(self, ratio: float = 0.20, expand_context: bool = True, seed: int = 42) -> None:
        self.ratio = ratio
        self.expand_context = expand_context
        self.rng = random.Random(seed)

    def filter(self, trajectory: Trajectory) -> FilteredEvidence:
        tree = trajectory.ensure_tree()
        valid_indices = _eligible_indices(tree)
        k = compute_budget_k(len(valid_indices), self.ratio)
        selected = self.rng.sample(valid_indices, k)
        return _expand_and_build_evidence(tree, selected, {}, self.expand_context)


class RuleBasedKeywordFilter:
    """Baseline 2 (Section 5.3): Selects nodes matching failure keywords ('error', 'failed', ...)."""

    def __init__(self, ratio: float = 0.20, expand_context: bool = True) -> None:
        self.ratio = ratio
        self.expand_context = expand_context

    def filter(self, trajectory: Trajectory) -> FilteredEvidence:
        tree = trajectory.ensure_tree()
        valid_indices = _eligible_indices(tree)
        k = compute_budget_k(len(valid_indices), self.ratio)

        def _kw_hits(idx: int) -> tuple[int, int]:
            text = f"{tree.nodes[idx].operator} {tree.nodes[idx].content}".lower()
            hits = sum(1 for kw in FAILURE_KEYWORDS if kw in text)
            return (-hits, tree.nodes[idx].exec_order)

        ranked = sorted(valid_indices, key=_kw_hits)
        selected = ranked[:k]
        return _expand_and_build_evidence(tree, selected, {}, self.expand_context)


class TopKExecutionOrderFilter:
    """Baseline 3 (Section 5.3): Selects the first K nodes in chronological execution order."""

    def __init__(self, ratio: float = 0.20, expand_context: bool = True) -> None:
        self.ratio = ratio
        self.expand_context = expand_context

    def filter(self, trajectory: Trajectory) -> FilteredEvidence:
        tree = trajectory.ensure_tree()
        valid_indices = sorted(
            _eligible_indices(tree),
            key=lambda i: tree.nodes[i].exec_order,
        )
        k = compute_budget_k(len(valid_indices), self.ratio)
        selected = valid_indices[:k]
        return _expand_and_build_evidence(tree, selected, {}, self.expand_context)


def full_trajectory_as_evidence(trajectory: Trajectory) -> FilteredEvidence:
    """Wrap an unfiltered trajectory as FilteredEvidence for Original (unenhanced) baseline runs."""
    tree = trajectory.ensure_tree()
    valid_indices = [
        i for i, n in enumerate(tree.nodes) if n.orig_node_id != "__virtual_root__"
    ]
    return _expand_and_build_evidence(
        tree=tree,
        selected_indices=valid_indices,
        score_map={},
        expand_context=False,
    )
