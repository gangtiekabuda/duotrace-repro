"""Synthetic multi-agent trajectory benchmark generator for testing and reproducing DUOTRACE.

Creates realistic hierarchical normal trajectories, outcome-verified replay trajectories,
and cascading failure trajectories (both Handcraft-style deep trees and Automated-style
compact trees, plus non-tree DAG traces for structural unrolling verification).
"""

from __future__ import annotations

import random
from duotrace.data.trajectory import StepNode, Trajectory


TASK_TEMPLATES = [
    {
        "category": "Information Retrieval",
        "topic": "quarterly revenue growth of CloudAI in Q3 2025",
        "query": "Find CloudAI's Q3 2025 quarterly revenue growth rate and compare it against Q2 2025.",
        "fact": "CloudAI reported Q3 2025 revenue of $412M (+18.4% QoQ) compared to $348M in Q2 2025.",
        "calc": "Growth delta = (412 - 348) / 348 = 18.39% QoQ.",
    },
    {
        "category": "Math & Logic Reasoning",
        "topic": "optimal warehouse allocation under capacity constraints",
        "query": "Compute the minimum shipping cost to allocate 120 units across Depot A and Depot B.",
        "fact": "Depot A capacity is 75 units at $12/unit; Depot B capacity is 60 units at $15/unit.",
        "calc": "Allocate 75 units to Depot A ($900) and 45 units to Depot B ($675), total = $1575.",
    },
    {
        "category": "Data Analysis",
        "topic": "anomaly rate in sensor telemetry CSV dataset",
        "query": "Analyze sensor_logs.csv to compute the 95th percentile latency and outlier ratio.",
        "fact": "Loaded 5,000 valid rows from sensor_logs.csv; mean latency 42.1ms, p95 latency 88.5ms.",
        "calc": "Outliers > 120ms count = 65 rows, outlier ratio = 65 / 5000 = 1.30%.",
    },
    {
        "category": "Programming & Debugging",
        "topic": "pagination off-by-one bug in REST endpoint",
        "query": "Diagnose and patch the duplicate record bug in the /api/items cursor paginator.",
        "fact": "Located cursor query `WHERE id >= :cursor` in repository/items.py causing boundary overlap.",
        "calc": "Updated filter to strict inequality `WHERE id > :cursor` and passed all 24 unit tests.",
    },
]


def _make_normal_tree(
    traj_id: str,
    template: dict[str, str],
    rng: random.Random,
    deep: bool = False,
    is_replay: bool = False,
) -> Trajectory:
    topic = template["topic"]
    query = template["query"]
    fact = template["fact"]
    calc = template["calc"]

    variant_phrase = rng.choice(["workflow", "execution plan", "subtask decomposition"])
    nodes: list[StepNode] = [
        StepNode(
            node_id="v0",
            agent="Orchestrator",
            operator="plan_task",
            content=f"Decomposing task via {variant_phrase} for: {query}",
            token_count=float(rng.randint(85, 130)),
            exec_order=0,
        ),
        StepNode(
            node_id="v1",
            agent="RetrieverAgent",
            operator="search_knowledge",
            content=f"Retrieved verified source documents on {topic}: {fact}",
            token_count=float(rng.randint(140, 210)),
            exec_order=1,
        ),
        StepNode(
            node_id="v2",
            agent="SourceVerifier",
            operator="verify_citation",
            content=f"Cross-checked retrieved evidence for {topic}; schema and figures consistent: {fact}",
            token_count=float(rng.randint(70, 115)),
            exec_order=2,
        ),
        StepNode(
            node_id="v3",
            agent="AnalystAgent",
            operator="run_python_analysis",
            content=f"Executed analytical computation for {topic}: {calc}",
            token_count=float(rng.randint(150, 230)),
            exec_order=3,
        ),
        StepNode(
            node_id="v4",
            agent="CodeSandbox",
            operator="execute_script",
            content=f"Python sandbox stdout verified with exit code 0: {calc}",
            token_count=float(rng.randint(60, 105)),
            exec_order=4,
        ),
        StepNode(
            node_id="v5",
            agent="SynthesizerAgent",
            operator="compose_answer",
            content=f"Synthesized final verified response answering '{query}': {fact} {calc}",
            token_count=float(rng.randint(110, 165)),
            exec_order=5,
        ),
    ]
    edges = [
        ("v0", "v1"),
        ("v1", "v2"),
        ("v0", "v3"),
        ("v3", "v4"),
        ("v0", "v5"),
    ]

    if deep:
        extra_nodes = [
            StepNode(
                node_id="v6",
                agent="RetrieverAgent",
                operator="fetch_table",
                content=f"Extracted structured table metrics supporting {topic}: {fact}",
                token_count=float(rng.randint(130, 195)),
                exec_order=6,
            ),
            StepNode(
                node_id="v7",
                agent="CriticAgent",
                operator="audit_consistency",
                content=f"Audited calculation consistency against query '{query}'; all constraints satisfied.",
                token_count=float(rng.randint(90, 135)),
                exec_order=7,
            ),
            StepNode(
                node_id="v8",
                agent="FormatterAgent",
                operator="format_report",
                content=f"Formatted structured summary for {topic} with verified figures: {calc}",
                token_count=float(rng.randint(95, 145)),
                exec_order=8,
            ),
        ]
        # Re-assign clean topological execution orders
        nodes = [
            nodes[0],  # v0 root
            nodes[1],  # v1
            nodes[2],  # v2 (child of v1)
            extra_nodes[0],  # v6 (child of v1)
            nodes[3],  # v3
            nodes[4],  # v4 (child of v3)
            extra_nodes[1],  # v7 (child of v3)
            nodes[5],  # v5
            extra_nodes[2],  # v8 (child of v5)
        ]
        for idx, node in enumerate(nodes):
            node.exec_order = idx
        edges = [
            ("v0", "v1"),
            ("v1", "v2"),
            ("v1", "v6"),
            ("v0", "v3"),
            ("v3", "v4"),
            ("v3", "v7"),
            ("v0", "v5"),
            ("v5", "v8"),
        ]

    return Trajectory(
        trajectory_id=traj_id,
        query=query,
        nodes=nodes,
        edges=edges,
        is_success=True,
        subset="handcraft" if deep else "automated",
        task_category=template["category"],
        is_replay=is_replay,
    )


def _inject_cascading_failure(base_traj: Trajectory, rng: random.Random, fault_idx: int) -> Trajectory:
    """Inject a root-cause anomaly at an upstream step and propagate realistic cascade symptoms."""
    # Choose an internal or early execution step (not the very last leaf) so errors cascade
    candidate_ids = ["v1", "v3", "v2", "v4"]
    root_cause_id = candidate_ids[fault_idx % len(candidate_ids)]
    idx_map = base_traj.node_index_map()
    rc_pos = idx_map[root_cause_id]
    rc_node = base_traj.nodes[rc_pos]

    fault_modes = [
        {
            "operator": "deprecated_sql_dump",
            "content": "CRITICAL HALLUCINATION: fabricated unrelated weather forecast coordinates [999.9, -999.9] NULL pointer!",
            "tokens": float(rng.randint(1450, 2200)),
        },
        {
            "operator": "malformed_tool_call",
            "content": "Tool invocation syntax corrupted: passed binary blob 0xDEADBEEF instead of query parameters; schema mismatch.",
            "tokens": float(rng.randint(15, 25)),
        },
        {
            "operator": "hallucinated_api",
            "content": "Invented non-existent endpoint https://internal.invalid/v999 returning gibberish payload ####@@@@!!!!",
            "tokens": float(rng.randint(1300, 1950)),
        },
    ]
    chosen_fault = fault_modes[fault_idx % len(fault_modes)]

    mutated_nodes: list[StepNode] = []
    for i, node in enumerate(base_traj.nodes):
        cloned = StepNode(
            node_id=node.node_id,
            agent=node.agent,
            operator=node.operator,
            content=node.content,
            token_count=node.token_count,
            exec_order=node.exec_order,
            orig_node_id=node.orig_node_id,
            metadata=dict(node.metadata),
        )
        if i == rc_pos:
            cloned.operator = chosen_fault["operator"]
            cloned.content = chosen_fault["content"]
            cloned.token_count = chosen_fault["tokens"]
        elif node.exec_order > rc_node.exec_order and node.node_id in {"v5", "v8"}:
            # Downstream consequence step: looks semantically close to normal task format
            # yet carries a cascading wrong conclusion (distracting naive keyword/full-context judges!)
            cloned.content = (
                f"Synthesized final response for '{base_traj.query}', "
                f"but upstream inputs were inconsistent so final output failed verification."
            )
        mutated_nodes.append(cloned)

    return Trajectory(
        trajectory_id=f"{base_traj.trajectory_id}_failed",
        query=base_traj.query,
        nodes=mutated_nodes,
        edges=list(base_traj.edges),
        is_success=False,
        failure_step_id=rc_node.node_id,
        failure_agent=rc_node.agent,
        multi_cause_relevance={rc_node.node_id: 2.0},
        subset=base_traj.subset,
        task_category=base_traj.task_category,
        is_replay=False,
    )


def generate_synthetic_benchmark(
    num_seed_normals: int = 16,
    num_replays: int = 24,
    num_handcraft_failures: int = 12,
    num_automated_failures: int = 20,
    seed: int = 42,
) -> dict[str, list[Trajectory]]:
    """Generate seed normal trajectories, verified replays, and cascading failure test sets."""
    rng = random.Random(seed)
    seed_normals: list[Trajectory] = []
    replays: list[Trajectory] = []
    failures: list[Trajectory] = []

    for i in range(num_seed_normals):
        tmpl = TASK_TEMPLATES[i % len(TASK_TEMPLATES)]
        seed_normals.append(
            _make_normal_tree(f"norm_{i}", tmpl, rng=rng, deep=(i % 2 == 0), is_replay=False)
        )

    for i in range(num_replays):
        tmpl = TASK_TEMPLATES[i % len(TASK_TEMPLATES)]
        replays.append(
            _make_normal_tree(f"replay_{i}", tmpl, rng=rng, deep=(i % 3 == 0), is_replay=True)
        )

    for i in range(num_handcraft_failures):
        tmpl = TASK_TEMPLATES[i % len(TASK_TEMPLATES)]
        base = _make_normal_tree(f"hc_{i}", tmpl, rng=rng, deep=True, is_replay=False)
        failures.append(_inject_cascading_failure(base, rng=rng, fault_idx=i))

    for i in range(num_automated_failures):
        tmpl = TASK_TEMPLATES[i % len(TASK_TEMPLATES)]
        base = _make_normal_tree(f"auto_{i}", tmpl, rng=rng, deep=False, is_replay=False)
        failures.append(_inject_cascading_failure(base, rng=rng, fault_idx=i + 1))

    return {
        "seed_normals": seed_normals,
        "replays": replays,
        "failures": failures,
    }
