"""Train and evaluate DUOTRACE on the official 184-instance Who&When benchmark
using pre-mistake truncated normal prefixes (`steps < mistake_step`) for training.

Workflow:
1. Load all 184 Who&When failure trajectories (58 Hand-Crafted + 126 Algorithm-Generated).
2. Truncate each trajectory strictly before `mistake_step` (`0 <= step < mistake_step`)
   to obtain normal execution prefix trees, then apply DUOTRACE Root-to-Node Path Extraction
   and near-duplicate consolidation.
3. Extract real 384-d Dual-View Semantic (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`)
   and Structural invocation features (cached on disk for fast reuse).
4. Evaluate on all 184 Who&When trajectories under:
   - Protocol A: Prefix-Train -> Full 184 Who&When Evaluation (Subset-Adapted & Unified Joint VAE)
   - Protocol B: Strict 5-Fold Out-of-Fold Cross-Validation (zero trajectory overlap between
     normal training prefixes and evaluated failure trajectories)
   - Candidate Filtering Baselines (Random, Rule-Based Keyword, Top-K Execution Order)
   - Table 2 Component Ablation Study on Who&When
   - Direct Unsupervised Top-1 / Top-3 Agent & Step Attribution (Non-LLM) + Optional Live LLM Judge
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.attribution.filter import (
    DuoTraceFilter,
    FilteredEvidence,
    RandomCandidateFilter,
    RuleBasedKeywordFilter,
    TopKExecutionOrderFilter,
    compute_budget_k,
)
from duotrace.attribution.judges import (
    CORRECTJudge,
    DirectPromptJudge,
    ECHOJudge,
    OpenAICompatibleLLMClient,
)
from duotrace.attribution.scorer import AnomalyScorer, TrajectoryScoreResult
from duotrace.config import DuoTraceConfig
from duotrace.data.augmentation import build_augmented_training_set
from duotrace.data.trajectory import Trajectory
from duotrace.data.who_and_when import (
    extract_pre_mistake_normal_prefixes,
    load_who_and_when_dataset,
)
from duotrace.evaluation.metrics import (
    compute_recall_at_ratio,
    evaluate_predictions,
    weighted_who_and_when_overall,
)
from duotrace.features.dual_view import DualViewFeatureExtractor, TrajectoryFeatures
from duotrace.training.trainer import DuoTraceTrainer


def load_or_build_feature_extractor(
    cfg: DuoTraceConfig,
    all_trajectories: list[Trajectory],
    cache_file: Path,
) -> DualViewFeatureExtractor:
    """Precompute and cache MiniLM single-text & text-pair embeddings for all 184 trajectories."""
    if cache_file.exists():
        print(f"Loading cached MiniLM embeddings from {cache_file} ...")
        with open(cache_file, "rb") as f:
            saved = pickle.load(f)
        # Build lightweight wrapper extractor seeded with precomputed caches (no model reload needed if full hit)
        cfg_hash = deepcopy(cfg.semantic)
        cfg_hash.backend = "hash"
        extractor = DualViewFeatureExtractor(cfg_hash)
        extractor._text_cache = saved["text_cache"]
        extractor._pair_cache = saved["pair_cache"]
        extractor.backend.phi_dim = saved["phi_dim"]
        extractor.backend.rho_dim = saved["rho_dim"]

        # Check if any text/pair is missing from cache
        missing_check = False
        for traj in all_trajectories:
            ancs = traj.ancestor_indices()
            for i, node in enumerate(traj.nodes):
                if (
                    node.agent not in extractor._text_cache
                    or node.operator not in extractor._text_cache
                    or node.content not in extractor._text_cache
                    or (traj.query, node.content) not in extractor._pair_cache
                ):
                    missing_check = True
                    break
                for a_idx in ancs[i]:
                    if (traj.nodes[a_idx].content, node.content) not in extractor._pair_cache:
                        missing_check = True
                        break
            if missing_check:
                break

        if not missing_check:
            print(
                f"Loaded {len(extractor._text_cache)} single-text embeddings and "
                f"{len(extractor._pair_cache)} text-pair embeddings from cache."
            )
            return extractor

    t0 = time.perf_counter()
    print(
        f"Extracting Dual-View embeddings via backend='{cfg.semantic.backend}' "
        f"(phi={cfg.semantic.phi_model_name}, rho={cfg.semantic.rho_model_name}) ..."
    )
    extractor = DualViewFeatureExtractor(cfg.semantic)
    extractor.extract_batch(all_trajectories)
    elapsed = time.perf_counter() - t0
    print(
        f"Encoded {len(extractor._text_cache)} unique texts and "
        f"{len(extractor._pair_cache)} unique pairs in {elapsed:.1f}s."
    )

    if cfg.semantic.backend != "hash":
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "phi_dim": extractor.phi_dim,
                    "rho_dim": extractor.rho_dim,
                    "text_cache": extractor._text_cache,
                    "pair_cache": extractor._pair_cache,
                },
                f,
            )
        print(f"Saved MiniLM embedding cache to {cache_file}")
    return extractor


def train_and_score_subset(
    cfg: DuoTraceConfig,
    extractor: DualViewFeatureExtractor,
    train_source_trajs: list[Trajectory],
    eval_trajs: list[Trajectory],
    verbose: bool = False,
) -> tuple[list[TrajectoryScoreResult], DuoTraceTrainer, int]:
    """Extract pre-mistake normal prefixes from `train_source_trajs`, augment, train VAE, and score `eval_trajs`."""
    normal_prefixes = extract_pre_mistake_normal_prefixes(train_source_trajs, min_prefix_nodes=1)
    augmented_train = build_augmented_training_set(
        seed_normal_trajectories=normal_prefixes,
        replay_trajectories=None,
        config=cfg.augmentation,
        embed_fn=extractor.embed_texts,
    )
    train_feats = extractor.extract_batch(augmented_train)
    eval_feats = extractor.extract_batch(eval_trajs)

    trainer = DuoTraceTrainer(cfg)
    trainer.fit(train_feats, verbose=verbose)

    scorer = AnomalyScorer(
        model=trainer.model,
        token_scaler=trainer.token_scaler,
        attribution_cfg=cfg.attribution,
        loss_cfg=cfg.training,
        device=trainer.device,
    )
    scores = scorer.score_batch(eval_feats)
    return scores, trainer, len(augmented_train)


def evaluate_direct_detector_attribution(
    trajectories: list[Trajectory],
    score_results: list[TrajectoryScoreResult],
) -> dict[str, float]:
    """Evaluate unsupervised Non-LLM attribution directly from ranking score R(v_i)."""
    top1_step_hits = 0
    top3_step_hits = 0
    top1_agent_hits = 0
    top3_agent_hits = 0
    rr_sum = 0.0
    n = len(trajectories)

    for traj, sc in zip(trajectories, score_results):
        gt_step = str(traj.failure_step_id)
        gt_agent = (traj.failure_agent or "").strip().lower()
        ranked_steps = sc.ranked_orig_node_ids()
        node_by_orig = {(nd.orig_node_id or nd.node_id): nd for nd in traj.nodes}
        ranked_agents = [
            node_by_orig[sid].agent.strip().lower()
            for sid in ranked_steps
            if sid in node_by_orig
        ]

        if ranked_steps and ranked_steps[0] == gt_step:
            top1_step_hits += 1
        if gt_step in ranked_steps[:3]:
            top3_step_hits += 1
        if ranked_agents and ranked_agents[0] == gt_agent:
            top1_agent_hits += 1
        if gt_agent in ranked_agents[:3]:
            top3_agent_hits += 1
        if gt_step in ranked_steps:
            rank_pos = ranked_steps.index(gt_step) + 1
            rr_sum += 1.0 / rank_pos

    if n == 0:
        return {}
    return {
        "top1_agent_acc": 100.0 * top1_agent_hits / n,
        "top1_step_acc": 100.0 * top1_step_hits / n,
        "top3_agent_acc": 100.0 * top3_agent_hits / n,
        "top3_step_acc": 100.0 * top3_step_hits / n,
        "mrr": rr_sum / n,
    }


def evaluate_evidence_list(
    trajectories: list[Trajectory],
    evidences: list[FilteredEvidence],
) -> dict[str, float]:
    """Compute primary R@K, expanded context coverage (V_sub), and token compression %."""
    cand_hits = 0
    context_hits = 0
    orig_tok_sum = 0.0
    filt_tok_sum = 0.0
    n = len(trajectories)

    for traj, ev in zip(trajectories, evidences):
        gt_step = str(traj.failure_step_id)
        if gt_step in set(ev.candidate_orig_ids):
            cand_hits += 1
        retained_ids = {(nd.orig_node_id or nd.node_id) for nd in ev.retained_nodes}
        if gt_step in retained_ids:
            context_hits += 1
        orig_tok_sum += ev.original_tokens
        filt_tok_sum += ev.filtered_tokens

    tok_reduction = 100.0 * (1.0 - filt_tok_sum / max(1.0, orig_tok_sum))
    return {
        "r_at_20": 100.0 * cand_hits / max(1, n),
        "context_coverage": 100.0 * context_hits / max(1, n),
        "token_reduction_pct": tok_reduction,
    }


def run_5fold_cv(
    cfg: DuoTraceConfig,
    extractor: DualViewFeatureExtractor,
    trajectories: list[Trajectory],
    num_folds: int = 5,
    seed: int = 42,
) -> list[TrajectoryScoreResult]:
    """Out-of-fold 5-fold cross-validation: train only on normal prefixes from 4 folds, test on held-out fold."""
    rng = random.Random(seed)
    indices = list(range(len(trajectories)))
    rng.shuffle(indices)

    folds: list[list[int]] = [indices[k::num_folds] for k in range(num_folds)]
    oof_scores: dict[int, TrajectoryScoreResult] = {}

    for k in range(num_folds):
        test_idx = folds[k]
        test_set = set(test_idx)
        train_trajs = [trajectories[i] for i in indices if i not in test_set]
        eval_trajs = [trajectories[i] for i in test_idx]

        fold_cfg = deepcopy(cfg)
        fold_cfg.training.seed = cfg.training.seed + k
        fold_scores, _, _ = train_and_score_subset(
            fold_cfg,
            extractor,
            train_source_trajs=train_trajs,
            eval_trajs=eval_trajs,
            verbose=False,
        )
        for idx_val, sc in zip(test_idx, fold_scores):
            oof_scores[idx_val] = sc

    return [oof_scores[i] for i in range(len(trajectories))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train on pre-mistake prefixes & test on Who&When.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "who_and_when"),
    )
    parser.add_argument(
        "--semantic-backend",
        type=str,
        choices=["huggingface", "hash", "auto"],
        default="huggingface",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--beta-kl", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.41)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--run-live-llm", action="store_true", help="Run live LLM judge if API key set.")
    parser.add_argument("--llm-model", type=str, default="qwen3.5-plus")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not (data_dir / "Hand-Crafted").exists():
        from scripts.download_who_and_when import download_who_and_when

        download_who_and_when(data_dir)

    print("=" * 84)
    print("DUOTRACE on Who&When Benchmark (184 Failure Trajectories)")
    print("Training Data: Normal Execution Prefixes Truncated Strictly Before `mistake_step`")
    print("=" * 84)

    dataset = load_who_and_when_dataset(data_dir, condense_text=True)
    hc_trajs = dataset["handcraft"]
    ag_trajs = dataset["automated"]
    all_trajs = dataset["all"]

    hc_prefixes = extract_pre_mistake_normal_prefixes(hc_trajs)
    ag_prefixes = extract_pre_mistake_normal_prefixes(ag_trajs)

    print(
        f"\n[1] Dataset & Normal Prefix Truncation Summary:\n"
        f"    Hand-Crafted (Magnetic-One)      : {len(hc_trajs)} test failures -> "
        f"{len(hc_prefixes)} valid normal prefixes (avg prefix len = "
        f"{np.mean([t.num_nodes for t in hc_prefixes]):.1f} steps)\n"
        f"    Algorithm-Generated (Automated)  : {len(ag_trajs)} test failures -> "
        f"{len(ag_prefixes)} valid normal prefixes (avg prefix len = "
        f"{np.mean([t.num_nodes for t in ag_prefixes]):.1f} steps; 20 have mistake_step=0)\n"
        f"    Total Normal Prefixes Extracted  : {len(hc_prefixes) + len(ag_prefixes)} "
        f"(all verified valid invocation trees: "
        f"{all(t.is_valid_tree() for t in hc_prefixes + ag_prefixes)})"
    )

    cfg = DuoTraceConfig()
    cfg.semantic.backend = args.semantic_backend
    cfg.semantic.max_length = 256
    cfg.training.epochs = args.epochs
    cfg.training.lr = args.lr
    cfg.training.beta_kl = args.beta_kl
    cfg.attribution.alpha_mutation = args.alpha

    cache_path = data_dir / "minilm_dual_view_cache.pkl"
    extractor = load_or_build_feature_extractor(cfg, all_trajs, cache_path)
    cfg.model.phi_dim = extractor.phi_dim
    cfg.model.rho_dim = extractor.rho_dim

    # -------------------------------------------------------------------------
    # Protocol A1: Subset-Adapted Prefix-Trained DUOTRACE (50 epochs each)
    # -------------------------------------------------------------------------
    print("\n[2] Training DUOTRACE Tree-LSTM VAE on Truncated Normal Prefixes (50 epochs)...")
    print("  -> Training on Hand-Crafted normal prefixes:")
    hc_scores, hc_trainer, hc_aug_n = train_and_score_subset(
        deepcopy(cfg), extractor, hc_trajs, hc_trajs, verbose=True
    )
    print(f"     (Augmented Hand-Crafted training trees: {hc_aug_n})")

    print("  -> Training on Algorithm-Generated (Automated) normal prefixes:")
    ag_scores, ag_trainer, ag_aug_n = train_and_score_subset(
        deepcopy(cfg), extractor, ag_trajs, ag_trajs, verbose=True
    )
    print(f"     (Augmented Automated training trees: {ag_aug_n})")

    # Save checkpoints
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    hc_trainer.save_checkpoint(ckpt_dir / "duotrace_who_and_when_handcraft.pt")
    ag_trainer.save_checkpoint(ckpt_dir / "duotrace_who_and_when_automated.pt")

    # Protocol A2: Unified Single Joint VAE trained on all 164 prefixes combined
    joint_scores, joint_trainer, joint_aug_n = train_and_score_subset(
        deepcopy(cfg), extractor, all_trajs, all_trajs, verbose=False
    )
    joint_trainer.save_checkpoint(ckpt_dir / "duotrace_who_and_when_joint.pt")
    joint_hc_scores = joint_scores[: len(hc_trajs)]
    joint_ag_scores = joint_scores[len(hc_trajs) :]

    # -------------------------------------------------------------------------
    # Protocol B: Strict 5-Fold Out-of-Fold Cross-Validation
    # -------------------------------------------------------------------------
    print("\n[3] Running Strict 5-Fold Out-of-Fold Cross-Validation (zero train/test trajectory overlap)...")
    oof_hc_scores = run_5fold_cv(deepcopy(cfg), extractor, hc_trajs, num_folds=5, seed=42)
    oof_ag_scores = run_5fold_cv(deepcopy(cfg), extractor, ag_trajs, num_folds=5, seed=42)

    # -------------------------------------------------------------------------
    # Candidate Filtering Comparison (DUOTRACE vs Random / Rule-Based / Top-K)
    # -------------------------------------------------------------------------
    dt_filter = DuoTraceFilter(cfg.attribution)
    rand_filter = RandomCandidateFilter(ratio=0.20, seed=42)
    rule_filter = RuleBasedKeywordFilter(ratio=0.20)
    topk_filter = TopKExecutionOrderFilter(ratio=0.20)

    filter_rows = [
        (
            "Random Filter",
            [rand_filter.filter(t) for t in hc_trajs],
            [rand_filter.filter(t) for t in ag_trajs],
        ),
        (
            "Top-K Execution Filter",
            [topk_filter.filter(t) for t in hc_trajs],
            [topk_filter.filter(t) for t in ag_trajs],
        ),
        (
            "Rule-Based Keyword Filter",
            [rule_filter.filter(t) for t in hc_trajs],
            [rule_filter.filter(t) for t in ag_trajs],
        ),
        (
            "DUOTRACE (Unified Joint VAE)",
            [dt_filter.filter(t, s) for t, s in zip(hc_trajs, joint_hc_scores)],
            [dt_filter.filter(t, s) for t, s in zip(ag_trajs, joint_ag_scores)],
        ),
        (
            "DUOTRACE (5-Fold Out-of-Fold)",
            [dt_filter.filter(t, s) for t, s in zip(hc_trajs, oof_hc_scores)],
            [dt_filter.filter(t, s) for t, s in zip(ag_trajs, oof_ag_scores)],
        ),
        (
            "DUOTRACE (Prefix-Trained)",
            [dt_filter.filter(t, s) for t, s in zip(hc_trajs, hc_scores)],
            [dt_filter.filter(t, s) for t, s in zip(ag_trajs, ag_scores)],
        ),
    ]

    print("\n[4] Candidate Filtering Performance on Who&When (Budget K = ceil(0.2 * N)):")
    print("-" * 102)
    print(
        f"{'Filtering Method':<30} | {'HC R@20%':>9} {'HC Cov%':>8} {'HC TokSav':>10} | "
        f"{'Au R@20%':>9} {'Au Cov%':>8} | {'Overall R@20%':>13} {'Overall Cov%':>12}"
    )
    print("-" * 102)

    summary_results: dict[str, Any] = {"filtering_comparison": {}}
    for label, hc_evs, ag_evs in filter_rows:
        m_hc = evaluate_evidence_list(hc_trajs, hc_evs)
        m_ag = evaluate_evidence_list(ag_trajs, ag_evs)
        ov_r20 = weighted_who_and_when_overall(m_hc["r_at_20"], m_ag["r_at_20"])
        ov_cov = weighted_who_and_when_overall(m_hc["context_coverage"], m_ag["context_coverage"])
        summary_results["filtering_comparison"][label] = {
            "handcraft": m_hc,
            "automated": m_ag,
            "overall_r_at_20": ov_r20,
            "overall_context_coverage": ov_cov,
        }
        print(
            f"{label:<30} | {m_hc['r_at_20']:8.2f}% {m_hc['context_coverage']:7.2f}% "
            f"{-m_hc['token_reduction_pct']:+9.1f}% | "
            f"{m_ag['r_at_20']:8.2f}% {m_ag['context_coverage']:7.2f}% | "
            f"{ov_r20:12.2f}% {ov_cov:11.2f}%"
        )
    print("-" * 102)
    print("Note: R@20% = primary top-20% suspect recall before context expansion (Table 2);")
    print("      Cov%  = root-cause recall inside retained evidence V_sub (parent + suspect + children).")

    # -------------------------------------------------------------------------
    # Sensitivity Across Candidate Proportions (Figure 5: 10% to 35%)
    # -------------------------------------------------------------------------
    print("\n[5] Candidate Recall Curve Across Top-K Proportions (Prefix-Trained & 5-Fold OOF):")
    print(f"{'Ratio':<10} | {'Prefix HC':>10} {'Prefix Au':>10} {'Prefix Ov':>10} | {'5-Fold HC':>10} {'5-Fold Au':>10} {'5-Fold Ov':>10}")
    print("-" * 80)
    for ratio in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        p_hc = compute_recall_at_ratio(hc_trajs, hc_scores, ratio=ratio)
        p_ag = compute_recall_at_ratio(ag_trajs, ag_scores, ratio=ratio)
        p_ov = weighted_who_and_when_overall(p_hc, p_ag)

        o_hc = compute_recall_at_ratio(hc_trajs, oof_hc_scores, ratio=ratio)
        o_ag = compute_recall_at_ratio(ag_trajs, oof_ag_scores, ratio=ratio)
        o_ov = weighted_who_and_when_overall(o_hc, o_ag)
        print(
            f"Top-{int(ratio*100):02d}%   | {p_hc:9.2f}% {p_ag:9.2f}% {p_ov:9.2f}% | "
            f"{o_hc:9.2f}% {o_ag:9.2f}% {o_ov:9.2f}%"
        )

    # -------------------------------------------------------------------------
    # Direct Unsupervised Non-LLM Attribution (Top-1 & Top-3 from R(v_i) alone)
    # -------------------------------------------------------------------------
    dir_hc = evaluate_direct_detector_attribution(hc_trajs, hc_scores)
    dir_ag = evaluate_direct_detector_attribution(ag_trajs, ag_scores)
    oof_dir_hc = evaluate_direct_detector_attribution(hc_trajs, oof_hc_scores)
    oof_dir_ag = evaluate_direct_detector_attribution(ag_trajs, oof_ag_scores)

    print("\n[6] Direct Zero-LLM Unsupervised Attribution (Ranking by R(v_i) alone, no LLM Judge):")
    print("-" * 92)
    print(
        f"{'Setting':<26} | {'HC Ag@1':>8} {'HC St@1':>8} {'HC St@3':>8} | "
        f"{'Au Ag@1':>8} {'Au St@1':>8} {'Au St@3':>8} | {'Ov Ag@1':>8} {'Ov St@1':>8}"
    )
    print("-" * 92)
    for tag, d_hc, d_ag in [
        ("DUOTRACE (5-Fold OOF)", oof_dir_hc, oof_dir_ag),
        ("DUOTRACE (Prefix-Trained)", dir_hc, dir_ag),
    ]:
        ov_ag1 = weighted_who_and_when_overall(d_hc["top1_agent_acc"], d_ag["top1_agent_acc"])
        ov_st1 = weighted_who_and_when_overall(d_hc["top1_step_acc"], d_ag["top1_step_acc"])
        print(
            f"{tag:<26} | {d_hc['top1_agent_acc']:7.2f}% {d_hc['top1_step_acc']:7.2f}% {d_hc['top3_step_acc']:7.2f}% | "
            f"{d_ag['top1_agent_acc']:7.2f}% {d_ag['top1_step_acc']:7.2f}% {d_ag['top3_step_acc']:7.2f}% | "
            f"{ov_ag1:7.2f}% {ov_st1:7.2f}%"
        )
    print("-" * 92)
    summary_results["direct_unsupervised"] = {
        "prefix_trained": {"handcraft": dir_hc, "automated": dir_ag},
        "oof_5fold": {"handcraft": oof_dir_hc, "automated": oof_dir_ag},
    }

    # -------------------------------------------------------------------------
    # Table 2 Component Ablation Study on Who&When
    # -------------------------------------------------------------------------
    if not args.skip_ablations:
        print("\n[7] Component Ablation Study on Who&When (R@20%, matching Table 2):")
        ablation_specs = [
            ("Full DUOTRACE Model", lambda c: None),
            ("w/o Root-to-Node Path Extraction", lambda c: setattr(c.augmentation, "enable_root_to_node_paths", False)),
            ("w/o Structure View", lambda c: setattr(c.model, "use_structure_view", False)),
            ("w/o Semantic View", lambda c: setattr(c.model, "use_semantic_view", False)),
            ("w/o Agent Loss", lambda c: setattr(c.training, "lambda_agent", 0.0)),
            ("w/o Operator Loss", lambda c: setattr(c.training, "lambda_operator", 0.0)),
            (
                "w/o Contextual Semantic Loss",
                lambda c: (
                    setattr(c.training, "lambda_content", 0.0),
                    setattr(c.training, "lambda_query", 0.0),
                    setattr(c.training, "lambda_history", 0.0),
                ),
            ),
            ("w/o Token NLL Loss", lambda c: setattr(c.training, "lambda_token", 0.0)),
            ("w/o KL Divergence (AE)", lambda c: setattr(c.training, "beta_kl", 0.0)),
        ]
        print("-" * 76)
        print(f"{'Variant':<34} | {'Handcraft R@20%':>16} | {'Automated R@20%':>16}")
        print("-" * 76)
        full_hc_r20 = None
        full_ag_r20 = None
        ablation_out = {}

        for v_name, mutator in ablation_specs:
            ab_cfg = deepcopy(cfg)
            mutator(ab_cfg)
            ab_hc_sc, _, _ = train_and_score_subset(ab_cfg, extractor, hc_trajs, hc_trajs, verbose=False)
            ab_ag_sc, _, _ = train_and_score_subset(ab_cfg, extractor, ag_trajs, ag_trajs, verbose=False)
            r_hc = compute_recall_at_ratio(hc_trajs, ab_hc_sc, ratio=0.20)
            r_ag = compute_recall_at_ratio(ag_trajs, ab_ag_sc, ratio=0.20)
            if full_hc_r20 is None:
                full_hc_r20, full_ag_r20 = r_hc, r_ag
                hc_str = f"{r_hc:6.2f}% (  --  )"
                ag_str = f"{r_ag:6.2f}% (  --  )"
            else:
                hc_str = f"{r_hc:6.2f}% ({r_hc - full_hc_r20:+6.2f})"
                ag_str = f"{r_ag:6.2f}% ({r_ag - full_ag_r20:+6.2f})"
            print(f"{v_name:<34} | {hc_str:>16} | {ag_str:>16}")
            ablation_out[v_name] = {"handcraft_r20": r_hc, "automated_r20": r_ag}
        print("-" * 76)
        summary_results["ablations"] = ablation_out

    # -------------------------------------------------------------------------
    # Optional Live LLM-as-a-Judge Evaluation
    # -------------------------------------------------------------------------
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if args.run_live_llm and api_key:
        print(f"\n[8] Running Live Downstream LLM Judges ({args.llm_model})...")
        client = OpenAICompatibleLLMClient(
            model=args.llm_model,
            api_key=api_key,
            base_url=args.base_url,
        )
        hc_evs = [dt_filter.filter(t, s) for t, s in zip(hc_trajs, hc_scores)]
        ag_evs = [dt_filter.filter(t, s) for t, s in zip(ag_trajs, ag_scores)]
        for j_name, judge in [
            ("DirectPrompt", DirectPromptJudge(client)),
            ("ECHO", ECHOJudge(client)),
            ("CORRECT", CORRECTJudge(client)),
        ]:
            orig_hc = evaluate_predictions(hc_trajs, [judge.attribute(t, None) for t in hc_trajs])
            orig_ag = evaluate_predictions(ag_trajs, [judge.attribute(t, None) for t in ag_trajs])
            dt_hc = evaluate_predictions(hc_trajs, [judge.attribute(t, ev) for t, ev in zip(hc_trajs, hc_evs)])
            dt_ag = evaluate_predictions(ag_trajs, [judge.attribute(t, ev) for t, ev in zip(ag_trajs, ag_evs)])
            print(
                f"  {j_name:<12} Original  : HC=({orig_hc.agent_accuracy:.1f}%, {orig_hc.step_accuracy:.1f}%) "
                f"Au=({orig_ag.agent_accuracy:.1f}%, {orig_ag.step_accuracy:.1f}%)\n"
                f"  {j_name:<12} +DUOTRACE : HC=({dt_hc.agent_accuracy:.1f}%, {dt_hc.step_accuracy:.1f}%) "
                f"Au=({dt_ag.agent_accuracy:.1f}%, {dt_ag.step_accuracy:.1f}%)"
            )

    # Save JSON summary and per-trajectory ranked outputs
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "who_and_when_results.json"
    preds_path = out_dir / "who_and_when_duotrace_rankings.jsonl"

    summary_path.write_text(json.dumps(summary_results, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(preds_path, "w", encoding="utf-8") as f:
        for traj, sc_pref, sc_oof in zip(
            hc_trajs + ag_trajs,
            hc_scores + ag_scores,
            oof_hc_scores + oof_ag_scores,
        ):
            ev = dt_filter.filter(traj, sc_pref)
            rec = {
                "trajectory_id": traj.trajectory_id,
                "subset": traj.subset,
                "num_steps": traj.num_nodes,
                "ground_truth_agent": traj.failure_agent,
                "ground_truth_step": traj.failure_step_id,
                "prefix_trained_top_k_candidates": ev.candidate_orig_ids,
                "prefix_trained_ranked_steps": sc_pref.ranked_orig_node_ids(),
                "oof_5fold_ranked_steps": sc_oof.ranked_orig_node_ids(),
                "retained_evidence_steps": [n.orig_node_id or n.node_id for n in ev.retained_nodes],
                "token_reduction_pct": round(ev.token_reduction_ratio * 100.0, 2),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved detailed JSON summary to : {summary_path}")
    print(f"Saved per-instance rankings to : {preds_path}")


if __name__ == "__main__":
    main()
