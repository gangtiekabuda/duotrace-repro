"""Reliable Normal Data Construction (Section 4.1):
1. Outcome-Verified Replay & Near-Duplicate Consolidation
2. Root-to-Node Path Extraction
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
import numpy as np

from duotrace.config import AugmentationConfig
from duotrace.data.trajectory import StepNode, Trajectory


@dataclass
class SourceTask:
    """Source benchmark task for Outcome-Verified Replay (Section 4.1).

    IMPORTANT (Section 4.1 lines 253-255):
    Reference answers or environment success checks live strictly inside `verifier`
    and are NEVER exposed to the trajectory generator.
    """

    task_id: str
    query: str
    context: str = ""
    verifier: Callable[[Trajectory], bool] = field(default=lambda _: True)
    task_category: str = "general"


class TrajectoryCandidateGenerator(Protocol):
    """Protocol for generating candidate multi-agent trajectories given (query, context)."""

    def generate(self, query: str, context: str, num_candidates: int) -> list[Trajectory]:
        ...


class LLMOutcomeVerifiedReplayer:
    """Generates diverse candidate trajectories using an LLM/MAS runner and verifies outcomes.

    Follows Section 4.1:
    - Uses ONLY the original query and available context (never reference answers).
    - Checks each generated trajectory with `task.verifier(traj)`.
    - Retains only trajectories that pass outcome verification.
    """

    def __init__(self, generator: TrajectoryCandidateGenerator) -> None:
        self.generator = generator

    def replay_tasks(
        self,
        tasks: list[SourceTask],
        candidates_per_task: int = 4,
    ) -> list[Trajectory]:
        verified: list[Trajectory] = []
        for task in tasks:
            candidates = self.generator.generate(
                query=task.query,
                context=task.context,
                num_candidates=candidates_per_task,
            )
            for idx, cand in enumerate(candidates):
                tree_cand = cand.ensure_tree()
                if task.verifier(tree_cand):
                    tree_cand.is_success = True
                    tree_cand.is_replay = True
                    tree_cand.task_category = task.task_category
                    if not tree_cand.trajectory_id:
                        tree_cand.trajectory_id = f"{task.task_id}_replay_{idx}"
                    verified.append(tree_cand)
        return verified


def _subtree_wl_signatures(traj: Trajectory) -> Counter[str]:
    """Compute canonical rooted subtree signatures (agent, operator, child signatures)."""
    tree = traj.ensure_tree()
    children = tree.children_indices()
    memo: dict[int, str] = {}
    bag: Counter[str] = Counter()

    def _sig(u: int) -> str:
        if u in memo:
            return memo[u]
        node = tree.nodes[u]
        child_sigs = sorted(_sig(v) for v in children[u])
        sig = f"({node.agent}:{node.operator}[{','.join(child_sigs)}])"
        memo[u] = sig
        bag[f"{node.agent}:{node.operator}:{len(children[u])}"] += 1
        bag[sig] += 1
        return sig

    _sig(tree.root_index())
    return bag


def structural_similarity(t1: Trajectory, t2: Trajectory) -> float:
    """Multiset Jaccard similarity over canonical rooted invocation subtree signatures."""
    b1 = _subtree_wl_signatures(t1)
    b2 = _subtree_wl_signatures(t2)
    keys = set(b1.keys()) | set(b2.keys())
    if not keys:
        return 1.0
    inter = sum(min(b1[k], b2[k]) for k in keys)
    union = sum(max(b1[k], b2[k]) for k in keys)
    return float(inter / max(1, union))


def _default_bow_vector(traj: Trajectory, dim: int = 256) -> np.ndarray:
    """Lightweight fallback bag-of-ngrams trajectory content embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    text = " ".join(n.content.lower() for n in traj.nodes)
    tokens = text.split()
    for tok in tokens:
        idx = hash(tok) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-8 else vec


def consolidate_near_duplicates(
    trajectories: list[Trajectory],
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    struct_threshold: float = 0.90,
    content_threshold: float = 0.92,
) -> list[Trajectory]:
    """Consolidate near-duplicate trajectories based on execution structure & content similarity.

    Preserves distinct successful execution paths while deduplicating near-identical runs
    (Section 4.1 lines 256-258).
    """
    if len(trajectories) <= 1:
        return list(trajectories)

    # Compute mean-pooled normalized content vector per trajectory
    traj_vecs: list[np.ndarray] = []
    for traj in trajectories:
        if embed_fn is not None:
            node_embs = embed_fn([n.content for n in traj.nodes])
            mean_vec = np.mean(node_embs, axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_vec))
            traj_vecs.append(mean_vec / norm if norm > 1e-8 else mean_vec)
        else:
            traj_vecs.append(_default_bow_vector(traj))

    kept_indices: list[int] = []
    for i, cand in enumerate(trajectories):
        is_duplicate = False
        for j in kept_indices:
            kept = trajectories[j]
            # Compare within same query/task or globally when structural + content both match
            cos_sim = float(np.dot(traj_vecs[i], traj_vecs[j]))
            if cos_sim >= content_threshold:
                s_sim = structural_similarity(cand, kept)
                if s_sim >= struct_threshold:
                    is_duplicate = True
                    break
        if not is_duplicate:
            kept_indices.append(i)

    return [trajectories[idx] for idx in kept_indices]


def extract_root_to_node_paths(
    trajectory: Trajectory,
    include_single_root: bool = False,
    max_paths: int | None = None,
) -> list[Trajectory]:
    """Extract root-to-node path trajectories from a verified successful trajectory (Section 4.1).

    For each node v_i in V, extracts the unique path from the root to v_i as a standalone
    tree trajectory preserving ancestor-descendant invocation dependencies at depth d_i.
    If `max_paths` is set and a long trajectory has more candidate paths than `max_paths`,
    uniformly subsamples across execution depths to avoid over-weighting very long traces.
    """
    tree = trajectory.ensure_tree()
    ancestors = tree.ancestor_indices()
    n = tree.num_nodes
    candidate_indices: list[int] = []

    for idx in range(n):
        path_indices = ancestors[idx] + [idx]
        if len(path_indices) == 1 and not include_single_root:
            continue
        if len(path_indices) == n:
            continue
        candidate_indices.append(idx)

    if max_paths is not None and max_paths > 0 and len(candidate_indices) > max_paths:
        positions = np.linspace(0, len(candidate_indices) - 1, num=max_paths, dtype=int)
        candidate_indices = [candidate_indices[int(p)] for p in sorted(set(positions))]

    extracted: list[Trajectory] = []
    for idx in candidate_indices:
        path_indices = ancestors[idx] + [idx]

        path_nodes: list[StepNode] = []
        for order_k, orig_idx in enumerate(path_indices):
            src = tree.nodes[orig_idx]
            path_nodes.append(
                StepNode(
                    node_id=src.node_id,
                    agent=src.agent,
                    operator=src.operator,
                    content=src.content,
                    token_count=src.token_count,
                    exec_order=order_k,
                    orig_node_id=src.orig_node_id,
                    metadata=dict(src.metadata),
                )
            )
        path_edges = [
            (path_nodes[k].node_id, path_nodes[k + 1].node_id)
            for k in range(len(path_nodes) - 1)
        ]
        target_id = tree.nodes[idx].node_id
        extracted.append(
            Trajectory(
                trajectory_id=f"{tree.trajectory_id}__path_to_{target_id}",
                query=tree.query,
                nodes=path_nodes,
                edges=path_edges,
                is_success=True,
                subset=tree.subset,
                task_category=tree.task_category,
                is_replay=tree.is_replay,
                metadata={**tree.metadata, "is_extracted_path": True, "source_traj_id": tree.trajectory_id},
            )
        )
    return extracted


def build_augmented_training_set(
    seed_normal_trajectories: list[Trajectory],
    replay_trajectories: list[Trajectory] | None = None,
    config: AugmentationConfig | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> list[Trajectory]:
    """Build the offline training dataset combining verified replay and root-to-node paths.

    Supports Table 2 data-augmentation ablations via `config.enable_replay` and
    `config.enable_root_to_node_paths`.
    """
    cfg = config or AugmentationConfig()
    base_normals = [t.ensure_tree() for t in seed_normal_trajectories if t.is_success is not False]

    if cfg.enable_replay and replay_trajectories:
        replays = [t.ensure_tree() for t in replay_trajectories if t.is_success is not False]
        combined_complete = consolidate_near_duplicates(
            base_normals + replays,
            embed_fn=embed_fn,
            struct_threshold=cfg.struct_sim_threshold,
            content_threshold=cfg.content_sim_threshold,
        )
    else:
        combined_complete = consolidate_near_duplicates(
            base_normals,
            embed_fn=embed_fn,
            struct_threshold=cfg.struct_sim_threshold,
            content_threshold=cfg.content_sim_threshold,
        )

    if not cfg.enable_root_to_node_paths:
        return combined_complete

    augmented: list[Trajectory] = list(combined_complete)
    for traj in combined_complete:
        augmented.extend(
            extract_root_to_node_paths(
                traj,
                include_single_root=cfg.include_single_root_path,
                max_paths=cfg.max_paths_per_trajectory,
            )
        )
    return augmented
