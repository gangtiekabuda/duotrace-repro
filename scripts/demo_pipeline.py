"""End-to-end runnable demonstration of DUOTRACE reproducing the full paper workflow:
1. Stage 1 (Offline): Outcome-Verified Replay + Near-Duplicate Consolidation + Root-to-Node Path Extraction
2. Dual-View Feature Extraction (Semantic phi & rho + Structural Invocation Adjacency A)
3. Child-Sum Tree-LSTM Multi-Objective VAE Training (50 epochs, Adam lr=2e-3, beta=0.01)
4. Stage 2 (Online): Posterior-Mean Reconstruction Scoring S(v_i), Trajectory Standardization Z(v_i),
   Parent-Relative Mutation Scoring Delta Z(v_i), Ranking R(v_i), and Top-20% Local Context Filtering
5. Downstream Attribution Comparison (Original vs. +DUOTRACE across Direct Prompt, ECHO, CORRECT)
6. Non-Tree Structural Unrolling demonstration (Section 3.1 & Section 5.6)
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.attribution.filter import DuoTraceFilter
from duotrace.attribution.judges import (
    CORRECTJudge,
    DirectPromptJudge,
    ECHOJudge,
    HeuristicDiagnosticLLMClient,
)
from duotrace.attribution.scorer import AnomalyScorer
from duotrace.config import DuoTraceConfig
from duotrace.data.augmentation import build_augmented_training_set
from duotrace.data.synthetic import generate_synthetic_benchmark
from duotrace.data.trajectory import StepNode, Trajectory
from duotrace.evaluation.metrics import (
    compute_recall_at_ratio,
    evaluate_predictions,
    weighted_who_and_when_overall,
)
from duotrace.features.dual_view import DualViewFeatureExtractor
from duotrace.training.trainer import DuoTraceTrainer


def run_demo() -> None:
    print("=" * 76)
    print("DUOTRACE: Cascade Failure Attribution for Multi-Agent Systems (Demo)")
    print("=" * 76)

    cfg = DuoTraceConfig()
    cfg.semantic.backend = "hash"  # Instant deterministic 384-d offline backend
    cfg.training.epochs = 50
    cfg.training.lr = 2e-3
    cfg.training.beta_kl = 0.01

    # 1. Generate synthetic normal + replay + cascading failure benchmark
    bench = generate_synthetic_benchmark(
        num_seed_normals=16,
        num_replays=24,
        num_handcraft_failures=15,
        num_automated_failures=25,
        seed=42,
    )
    extractor = DualViewFeatureExtractor(cfg.semantic)

    augmented_train = build_augmented_training_set(
        seed_normal_trajectories=bench["seed_normals"],
        replay_trajectories=bench["replays"],
        config=cfg.augmentation,
        embed_fn=extractor.embed_texts,
    )
    print(
        f"\n[1] Offline Data Augmentation:\n"
        f"    Seed normal trajectories      : {len(bench['seed_normals'])}\n"
        f"    Outcome-verified replays      : {len(bench['replays'])}\n"
        f"    Total augmented training trees: {len(augmented_train)} (after dedup + root-to-node paths)"
    )

    # 2. Extract dual-view features & train Tree-LSTM VAE
    print("\n[2] Extracting Dual-View Features & Training Child-Sum Tree-LSTM VAE (50 epochs)...")
    train_feats = extractor.extract_batch(augmented_train)
    trainer = DuoTraceTrainer(cfg)
    trainer.fit(train_feats, verbose=True)

    # 3. Online Anomaly Scoring & Candidate Recall R@20%
    failures = bench["failures"]
    hc_failures = [t for t in failures if t.subset == "handcraft"]
    auto_failures = [t for t in failures if t.subset == "automated"]

    scorer = AnomalyScorer(
        model=trainer.model,
        token_scaler=trainer.token_scaler,
        attribution_cfg=cfg.attribution,
        loss_cfg=cfg.training,
        device=trainer.device,
    )

    hc_scores = scorer.score_batch(extractor.extract_batch(hc_failures))
    auto_scores = scorer.score_batch(extractor.extract_batch(auto_failures))

    hc_r20 = compute_recall_at_ratio(hc_failures, hc_scores, ratio=0.20)
    auto_r20 = compute_recall_at_ratio(auto_failures, auto_scores, ratio=0.20)
    print(
        f"\n[3] Candidate Root-Cause Recall (R@20% before context expansion):\n"
        f"    Handcraft R@20% : {hc_r20:.2f}%\n"
        f"    Automated R@20% : {auto_r20:.2f}%"
    )

    # 4. Downstream Attribution Comparison (Table 1 format)
    dt_filter = DuoTraceFilter(cfg.attribution)
    hc_evidences = [dt_filter.filter(t, s) for t, s in zip(hc_failures, hc_scores)]
    auto_evidences = [dt_filter.filter(t, s) for t, s in zip(auto_failures, auto_scores)]

    llm_client = HeuristicDiagnosticLLMClient()
    judges = [
        ("Direct Prompt", DirectPromptJudge(llm_client)),
        ("ECHO", ECHOJudge(llm_client)),
        ("CORRECT", CORRECTJudge(llm_client)),
    ]

    print("\n[4] Downstream Failure Attribution Performance (Original vs. +DUOTRACE):")
    header = (
        f"{'Method':<15} {'Variant':<12} | {'HC Ag':>6} {'HC St':>6} | "
        f"{'Au Ag':>6} {'Au St':>6} | {'Ov Ag':>6} {'Ov St':>6} | {'Tok Sav':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for name, judge in judges:
        orig_hc = evaluate_predictions(hc_failures, [judge.attribute(t, None) for t in hc_failures])
        orig_au = evaluate_predictions(auto_failures, [judge.attribute(t, None) for t in auto_failures])
        orig_ov_ag = weighted_who_and_when_overall(orig_hc.agent_accuracy, orig_au.agent_accuracy)
        orig_ov_st = weighted_who_and_when_overall(orig_hc.step_accuracy, orig_au.step_accuracy)

        dt_hc = evaluate_predictions(
            hc_failures,
            [judge.attribute(t, ev) for t, ev in zip(hc_failures, hc_evidences)],
        )
        dt_au = evaluate_predictions(
            auto_failures,
            [judge.attribute(t, ev) for t, ev in zip(auto_failures, auto_evidences)],
        )
        dt_ov_ag = weighted_who_and_when_overall(dt_hc.agent_accuracy, dt_au.agent_accuracy)
        dt_ov_st = weighted_who_and_when_overall(dt_hc.step_accuracy, dt_au.step_accuracy)

        orig_tok = orig_hc.total_tokens + orig_au.total_tokens
        dt_tok = dt_hc.total_tokens + dt_au.total_tokens
        tok_saving = 100.0 * (1.0 - dt_tok / max(1, orig_tok))

        print(
            f"{name:<15} {'Original':<12} | {orig_hc.agent_accuracy:6.1f} {orig_hc.step_accuracy:6.1f} | "
            f"{orig_au.agent_accuracy:6.1f} {orig_au.step_accuracy:6.1f} | "
            f"{orig_ov_ag:6.1f} {orig_ov_st:6.1f} | {'--':>8}"
        )
        print(
            f"{'':<15} {'+DUOTRACE':<12} | {dt_hc.agent_accuracy:6.1f} {dt_hc.step_accuracy:6.1f} | "
            f"{dt_au.agent_accuracy:6.1f} {dt_au.step_accuracy:6.1f} | "
            f"{dt_ov_ag:6.1f} {dt_ov_st:6.1f} | {-tok_saving:+7.1f}%"
        )
        print(
            f"{'':<15} {'Delta':<12} | {dt_hc.agent_accuracy - orig_hc.agent_accuracy:+6.1f} "
            f"{dt_hc.step_accuracy - orig_hc.step_accuracy:+6.1f} | "
            f"{dt_au.agent_accuracy - orig_au.agent_accuracy:+6.1f} "
            f"{dt_au.step_accuracy - orig_au.step_accuracy:+6.1f} | "
            f"{dt_ov_ag - orig_ov_ag:+6.1f} {dt_ov_st - orig_ov_st:+6.1f} | {'':>8}"
        )
        print("-" * len(header))

    # 5. Non-tree DAG + cycle trace structural unrolling showcase
    dag_trace = Trajectory(
        trajectory_id="non_tree_longrca_demo",
        query="Find CloudAI's Q3 2025 quarterly revenue growth rate.",
        nodes=[
            StepNode("s0", "Orchestrator", "plan_task", "Decomposing task for CloudAI Q3 2025 revenue.", 95.0, 0),
            StepNode("s1", "RetrieverAgent", "malformed_tool_call", "CRITICAL HALLUCINATION: binary blob 0xDEADBEEF!", 1800.0, 1),
            StepNode("s2", "AnalystAgent", "run_python_analysis", "Executed analytical computation for CloudAI.", 170.0, 2),
            StepNode("s3", "SynthesizerAgent", "compose_answer", "Shared aggregator failed verification.", 130.0, 3),
        ],
        # Diamond DAG (s1 -> s3 and s2 -> s3) + retry feedback edge (s3 -> s2)
        edges=[("s0", "s1"), ("s0", "s2"), ("s1", "s3"), ("s2", "s3"), ("s3", "s2")],
        failure_step_id="s1",
        failure_agent="RetrieverAgent",
    )
    unrolled = dag_trace.ensure_tree()
    dag_score = scorer.score(extractor.extract(unrolled))
    print(
        f"\n[5] Non-Tree Structural Unrolling Verification (Section 3.1 & 5.6):\n"
        f"    Original DAG/Cycle valid tree? : {dag_trace.is_valid_tree()} ({dag_trace.num_nodes} nodes, {len(dag_trace.edges)} edges)\n"
        f"    Unrolled trajectory valid tree?: {unrolled.is_valid_tree()} ({unrolled.num_nodes} unrolled tree nodes)\n"
        f"    Ranked original suspect steps  : {dag_score.ranked_orig_node_ids()} (Ground-truth root cause: 's1')"
    )


if __name__ == "__main__":
    run_demo()
