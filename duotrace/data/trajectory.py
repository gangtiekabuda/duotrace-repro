"""Multi-agent execution trajectory representation and structural unrolling (Section 3.1 & 5.6)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


def estimate_tokens(text: str) -> float:
    """Fallback token count estimator (~1.3 tokens per whitespace word + punctuation)."""
    if not text:
        return 1.0
    words = len(text.split())
    return float(max(1, int(round(words * 1.35))))


@dataclass
class StepNode:
    """A single execution step v_i = <a_i, o_i, x_i> in a multi-agent trajectory (Section 3.1).

    Attributes:
        node_id: Unique node identifier within the tree T = (V, E).
        agent: Acting agent identity a_i in A.
        operator: Invoked operator or tool o_i in O.
        content: Textual payload x_i.
        token_count: Observed node-level token consumption y_{t_i} (Eq. 4).
        exec_order: Integer execution order index (0-indexed chronological order).
        orig_node_id: Original step ID prior to structural unrolling (for non-tree traces).
        metadata: Optional auxiliary step metadata.
    """

    node_id: str
    agent: str
    operator: str
    content: str
    token_count: float | None = None
    exec_order: int = 0
    orig_node_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.token_count is None:
            self.token_count = estimate_tokens(self.content)
        else:
            self.token_count = float(self.token_count)
        if self.orig_node_id is None:
            self.orig_node_id = self.node_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "agent": self.agent,
            "operator": self.operator,
            "content": self.content,
            "token_count": self.token_count,
            "exec_order": self.exec_order,
            "orig_node_id": self.orig_node_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_order: int = 0) -> "StepNode":
        node_id = str(data.get("node_id", data.get("step_id", data.get("id", default_order))))
        return cls(
            node_id=node_id,
            agent=str(data.get("agent", data.get("role", data.get("name", "unknown_agent")))),
            operator=str(data.get("operator", data.get("tool", data.get("action", "respond")))),
            content=str(data.get("content", data.get("message", data.get("text", "")))),
            token_count=data.get("token_count", data.get("tokens", None)),
            exec_order=int(data.get("exec_order", default_order)),
            orig_node_id=str(data.get("orig_node_id", node_id)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Trajectory:
    """Rooted directed execution tree T = (V, E) for a multi-agent run (Section 3.1).

    Edges (u, v) in `edges` encode parent-child invocation dependencies (u directly invokes v).
    If a loaded trace is not yet a valid rooted tree (e.g., DAG or cyclic call graph), call
    `trajectory.ensure_tree()` or `structural_unroll(...)` to convert it via structural unrolling.
    """

    trajectory_id: str
    query: str
    nodes: list[StepNode]
    edges: list[tuple[str, str]] = field(default_factory=list)
    is_success: bool | None = None
    failure_step_id: str | None = None
    failure_agent: str | None = None
    multi_cause_relevance: dict[str, float] | None = None
    subset: str = "default"
    task_category: str = "general"
    is_replay: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError(f"Trajectory '{self.trajectory_id}' must contain at least one node.")
        # If no edges were supplied for a multi-node sequential log, chain sequentially
        if len(self.nodes) > 1 and not self.edges and self.metadata.get("auto_chain", False):
            ordered = sorted(self.nodes, key=lambda n: n.exec_order)
            self.edges = [
                (ordered[idx].node_id, ordered[idx + 1].node_id)
                for idx in range(len(ordered) - 1)
            ]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def node_index_map(self) -> dict[str, int]:
        return {node.node_id: idx for idx, node in enumerate(self.nodes)}

    def get_node(self, node_id: str) -> StepNode:
        idx_map = self.node_index_map()
        if node_id not in idx_map:
            raise KeyError(f"Node '{node_id}' not found in trajectory '{self.trajectory_id}'.")
        return self.nodes[idx_map[node_id]]

    def is_valid_tree(self) -> bool:
        """Check whether (V, E) forms a single-rooted directed acyclic tree."""
        n = len(self.nodes)
        if n == 1:
            return len(self.edges) == 0
        if len(self.edges) != n - 1:
            return False

        idx_map = self.node_index_map()
        in_deg = [0] * n
        children: list[list[int]] = [[] for _ in range(n)]
        for u_id, v_id in self.edges:
            if u_id not in idx_map or v_id not in idx_map or u_id == v_id:
                return False
            u, v = idx_map[u_id], idx_map[v_id]
            in_deg[v] += 1
            if in_deg[v] > 1:
                return False
            children[u].append(v)

        roots = [i for i, deg in enumerate(in_deg) if deg == 0]
        if len(roots) != 1:
            return False

        visited = set()
        queue = deque([roots[0]])
        while queue:
            curr = queue.popleft()
            if curr in visited:
                return False
            visited.add(curr)
            for child in children[curr]:
                queue.append(child)
        return len(visited) == n

    def ensure_tree(self, max_cycle_repeats: int = 1, max_depth: int = 64) -> "Trajectory":
        """Return self if already a valid rooted tree, else apply structural unrolling."""
        if self.is_valid_tree():
            return self
        return structural_unroll(
            self,
            max_cycle_repeats=max_cycle_repeats,
            max_depth=max_depth,
        )

    def root_index(self) -> int:
        idx_map = self.node_index_map()
        has_parent = {idx_map[v] for _, v in self.edges if v in idx_map}
        roots = [i for i in range(len(self.nodes)) if i not in has_parent]
        if not roots:
            return 0
        return min(roots, key=lambda i: self.nodes[i].exec_order)

    @property
    def root_id(self) -> str:
        return self.nodes[self.root_index()].node_id

    def parent_indices(self) -> list[int]:
        """Return parent index pi(v_i) for each node index i (-1 for root)."""
        n = len(self.nodes)
        idx_map = self.node_index_map()
        parents = [-1] * n
        for u_id, v_id in self.edges:
            if u_id in idx_map and v_id in idx_map:
                parents[idx_map[v_id]] = idx_map[u_id]
        return parents

    def children_indices(self) -> list[list[int]]:
        """Return direct children indices C(v_i) for each node index i."""
        n = len(self.nodes)
        idx_map = self.node_index_map()
        children: list[list[int]] = [[] for _ in range(n)]
        for u_id, v_id in self.edges:
            if u_id in idx_map and v_id in idx_map:
                children[idx_map[u_id]].append(idx_map[v_id])
        return children

    def ancestor_indices(self) -> list[list[int]]:
        """Return proper ancestor indices A_i (ordered root -> parent) for each node i."""
        parents = self.parent_indices()
        n = len(self.nodes)
        ancestors: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            chain: list[int] = []
            curr = parents[i]
            visited = {i}
            while curr != -1 and curr not in visited:
                chain.append(curr)
                visited.add(curr)
                curr = parents[curr]
            chain.reverse()
            ancestors[i] = chain
        return ancestors

    def adjacency_matrix(self) -> list[list[int]]:
        """Return N x N binary invocation adjacency matrix A (A_ij = 1 iff v_i invokes v_j)."""
        n = len(self.nodes)
        idx_map = self.node_index_map()
        mat = [[0] * n for _ in range(n)]
        for u_id, v_id in self.edges:
            if u_id in idx_map and v_id in idx_map:
                mat[idx_map[u_id]][idx_map[v_id]] = 1
        return mat

    def node_heights(self) -> list[int]:
        """Compute bottom-up subtree height of each node (0 for leaves, 1 + max child height)."""
        n = len(self.nodes)
        children = self.children_indices()
        heights = [-1] * n

        def _dfs(u: int, visiting: set[int]) -> int:
            if heights[u] != -1:
                return heights[u]
            if not children[u]:
                heights[u] = 0
                return 0
            max_ch = 0
            visiting.add(u)
            for v in children[u]:
                if v not in visiting:
                    max_ch = max(max_ch, _dfs(v, visiting) + 1)
            visiting.remove(u)
            heights[u] = max_ch
            return max_ch

        for idx in range(n):
            if heights[idx] == -1:
                _dfs(idx, set())
        return heights

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "query": self.query,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [[u, v] for u, v in self.edges],
            "is_success": self.is_success,
            "failure_step_id": self.failure_step_id,
            "failure_agent": self.failure_agent,
            "multi_cause_relevance": self.multi_cause_relevance,
            "subset": self.subset,
            "task_category": self.task_category,
            "is_replay": self.is_replay,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trajectory":
        raw_nodes = data.get("nodes", data.get("history", data.get("steps", [])))
        nodes = [StepNode.from_dict(n, default_order=i) for i, n in enumerate(raw_nodes)]
        raw_edges = data.get("edges", [])
        edges: list[tuple[str, str]] = []
        if raw_edges:
            for edge in raw_edges:
                if isinstance(edge, (list, tuple)) and len(edge) == 2:
                    edges.append((str(edge[0]), str(edge[1])))
                elif isinstance(edge, dict):
                    edges.append((str(edge["source"]), str(edge["target"])))
        else:
            # Check if parent_id is embedded inside node records; else chain linearly
            has_parent_field = any("parent_id" in n and n["parent_id"] is not None for n in raw_nodes)
            if has_parent_field:
                for n_raw, n_obj in zip(raw_nodes, nodes):
                    pid = n_raw.get("parent_id")
                    if pid is not None:
                        edges.append((str(pid), n_obj.node_id))
            elif len(nodes) > 1:
                ordered = sorted(nodes, key=lambda item: item.exec_order)
                edges = [
                    (ordered[idx].node_id, ordered[idx + 1].node_id)
                    for idx in range(len(ordered) - 1)
                ]

        return cls(
            trajectory_id=str(data.get("trajectory_id", data.get("question_id", data.get("id", "traj_0")))),
            query=str(data.get("query", data.get("question", data.get("task", "")))),
            nodes=nodes,
            edges=edges,
            is_success=data.get("is_success"),
            failure_step_id=(
                str(data["failure_step_id"])
                if data.get("failure_step_id") is not None
                else (
                    str(data["mistake_step"])
                    if data.get("mistake_step") is not None
                    else None
                )
            ),
            failure_agent=data.get("failure_agent", data.get("mistake_agent")),
            multi_cause_relevance=data.get("multi_cause_relevance"),
            subset=str(data.get("subset", "default")),
            task_category=str(data.get("task_category", "general")),
            is_replay=bool(data.get("is_replay", False)),
            metadata=dict(data.get("metadata", {})),
        )


def structural_unroll(
    trajectory: Trajectory,
    max_cycle_repeats: int = 1,
    max_depth: int = 64,
) -> Trajectory:
    """Convert a non-tree trace (DAG, multi-parent, or cyclic graph) into a rooted tree.

    Implements structural unrolling as described in Section 3.1, Section 5.6 (LongRCA),
    and Limitations: shared nodes invoked along multiple branches are duplicated into distinct
    tree node instances while preserving `orig_node_id` for downstream root-cause mapping.
    """
    if trajectory.is_valid_tree():
        return trajectory

    idx_map = trajectory.node_index_map()
    adj: dict[str, list[str]] = defaultdict(list)
    in_deg: dict[str, int] = {n.node_id: 0 for n in trajectory.nodes}

    for u_id, v_id in trajectory.edges:
        if u_id in idx_map and v_id in idx_map:
            if v_id not in adj[u_id]:
                adj[u_id].append(v_id)
                in_deg[v_id] += 1

    # Order outgoing edges by execution order of target node
    for u_id in adj:
        adj[u_id].sort(key=lambda nid: trajectory.nodes[idx_map[nid]].exec_order)

    candidate_roots = [nid for nid, deg in in_deg.items() if deg == 0]
    if not candidate_roots:
        # Pure cycle graph: pick earliest node in execution order as root
        earliest = min(trajectory.nodes, key=lambda n: n.exec_order)
        candidate_roots = [earliest.node_id]
    else:
        candidate_roots.sort(key=lambda nid: trajectory.nodes[idx_map[nid]].exec_order)

    unrolled_nodes: list[StepNode] = []
    unrolled_edges: list[tuple[str, str]] = []
    occurrence_counts: dict[str, int] = defaultdict(int)
    exec_counter = 0

    def _clone_step(orig_id: str) -> StepNode:
        nonlocal exec_counter
        orig = trajectory.nodes[idx_map[orig_id]]
        occ = occurrence_counts[orig_id]
        occurrence_counts[orig_id] += 1
        new_id = orig_id if occ == 0 else f"{orig_id}__unroll_{occ}"
        cloned = StepNode(
            node_id=new_id,
            agent=orig.agent,
            operator=orig.operator,
            content=orig.content,
            token_count=orig.token_count,
            exec_order=exec_counter,
            orig_node_id=orig.orig_node_id or orig.node_id,
            metadata=dict(orig.metadata),
        )
        exec_counter += 1
        unrolled_nodes.append(cloned)
        return cloned

    def _expand(orig_id: str, path_counts: dict[str, int], depth: int) -> StepNode:
        current_node = _clone_step(orig_id)
        if depth >= max_depth:
            return current_node

        next_path_counts = dict(path_counts)
        next_path_counts[orig_id] = next_path_counts.get(orig_id, 0) + 1

        for child_orig_id in adj.get(orig_id, []):
            # Guard cycles along the active ancestor call stack
            if next_path_counts.get(child_orig_id, 0) > max_cycle_repeats:
                continue
            if next_path_counts.get(child_orig_id, 0) == max_cycle_repeats:
                # Materialize terminal re-invocation leaf without recursing further
                leaf_child = _clone_step(child_orig_id)
                unrolled_edges.append((current_node.node_id, leaf_child.node_id))
                continue
            child_node = _expand(child_orig_id, next_path_counts, depth + 1)
            unrolled_edges.append((current_node.node_id, child_node.node_id))
        return current_node

    if len(candidate_roots) == 1:
        _expand(candidate_roots[0], {}, 0)
    else:
        # Multiple roots: create a synthetic root dispatcher invoking each root branch
        virtual_root = StepNode(
            node_id="__virtual_root__",
            agent="SystemDispatcher",
            operator="dispatch_root",
            content=trajectory.query,
            token_count=estimate_tokens(trajectory.query),
            exec_order=exec_counter,
            orig_node_id="__virtual_root__",
        )
        exec_counter += 1
        unrolled_nodes.append(virtual_root)
        for r_id in candidate_roots:
            branch_root = _expand(r_id, {}, 1)
            unrolled_edges.append((virtual_root.node_id, branch_root.node_id))

    # Any unreachable disconnected components are attached under the root so no step is lost
    covered_orig = {n.orig_node_id for n in unrolled_nodes}
    root_node_id = unrolled_nodes[0].node_id
    for orig_node in sorted(trajectory.nodes, key=lambda n: n.exec_order):
        if (orig_node.orig_node_id or orig_node.node_id) not in covered_orig:
            extra_branch = _expand(orig_node.node_id, {}, 1)
            unrolled_edges.append((root_node_id, extra_branch.node_id))
            covered_orig.update(n.orig_node_id for n in unrolled_nodes)

    return Trajectory(
        trajectory_id=trajectory.trajectory_id,
        query=trajectory.query,
        nodes=unrolled_nodes,
        edges=unrolled_edges,
        is_success=trajectory.is_success,
        failure_step_id=trajectory.failure_step_id,
        failure_agent=trajectory.failure_agent,
        multi_cause_relevance=trajectory.multi_cause_relevance,
        subset=trajectory.subset,
        task_category=trajectory.task_category,
        is_replay=trajectory.is_replay,
        metadata={**trajectory.metadata, "unrolled": True},
    )


def load_trajectories_jsonl(path: str | Path) -> list[Trajectory]:
    """Load trajectories from a JSONL or JSON array file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        records = json.loads(text)
        return [Trajectory.from_dict(item) for item in records]
    trajectories: list[Trajectory] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            trajectories.append(Trajectory.from_dict(json.loads(stripped)))
    return trajectories


def save_trajectories_jsonl(trajectories: list[Trajectory], path: str | Path) -> None:
    """Save a list of trajectories to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
