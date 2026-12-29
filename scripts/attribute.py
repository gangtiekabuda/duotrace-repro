"""CLI script for online anomaly scoring, candidate filtering, and LLM failure attribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.attribution.filter import (
    DuoTraceFilter,
    RandomCandidateFilter,
    RuleBasedKeywordFilter,
    TopKExecutionOrderFilter,
    full_trajectory_as_evidence,
)
from duotrace.attribution.judges import (
    CORRECTJudge,
    DirectPromptJudge,
    ECHOJudge,
    HeuristicDiagnosticLLMClient,
    OpenAICompatibleLLMClient,
)
from duotrace.attribution.scorer import AnomalyScorer
from duotrace.data.synthetic import generate_synthetic_benchmark
from duotrace.data.trajectory import load_trajectories_jsonl
from duotrace.evaluation.metrics import (
    compute_ndcg_at_k,
    compute_recall_at_ratio,
    evaluate_predictions,
)
from duotrace.features.dual_view import DualViewFeatureExtractor
from duotrace.training.trainer import DuoTraceTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DUOTRACE online failure attribution.")
    parser.add_argument("--ckpt", type=str, required=True, help="Trained DUOTRACE checkpoint (.pt).")
    parser.add_argument("--eval-jsonl", type=str, default=None, help="Failed trajectories JSONL.")
    parser.add_argument(
        "--filter",
        type=str,
        choices=["duotrace", "random", "rule", "topk", "none"],
        default="duotrace",
    )
    parser.add_argument(
        "--judge",
        type=str,
        choices=["direct", "echo", "correct"],
        default="correct",
    )
    parser.add_argument("--candidate-ratio", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--llm-model", type=str, default="qwen3.5-plus")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--mock-llm", action="store_true", help="Use offline heuristic LLM simulator.")
    parser.add_argument("--output-jsonl", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trainer = DuoTraceTrainer.load_checkpoint(args.ckpt)
    cfg = trainer.config

    if args.candidate_ratio is not None:
        cfg.attribution.candidate_ratio = args.candidate_ratio
    if args.alpha is not None:
        cfg.attribution.alpha_mutation = args.alpha

    if args.eval_jsonl:
        failures = load_trajectories_jsonl(args.eval_jsonl)
    else:
        failures = generate_synthetic_benchmark(seed=cfg.training.seed)["failures"]

    extractor = DualViewFeatureExtractor(cfg.semantic)
    eval_features = extractor.extract_batch(failures)

    scorer = AnomalyScorer(
        model=trainer.model,
        token_scaler=trainer.token_scaler,
        attribution_cfg=cfg.attribution,
        loss_cfg=cfg.training,
        device=trainer.device,
    )
    score_results = scorer.score_batch(eval_features)
    r_at_20 = compute_recall_at_ratio(failures, score_results, ratio=cfg.attribution.candidate_ratio)
    print(f"Candidate Selection Recall R@{int(cfg.attribution.candidate_ratio * 100)}%: {r_at_20:.2f}%")

    if args.mock_llm:
        client = HeuristicDiagnosticLLMClient()
    else:
        client = OpenAICompatibleLLMClient(
            model=args.llm_model,
            api_key=args.api_key,
            base_url=args.base_url,
        )

    if args.judge == "direct":
        judge = DirectPromptJudge(client)
    elif args.judge == "echo":
        judge = ECHOJudge(client)
    else:
        judge = CORRECTJudge(client)

    dt_filter = DuoTraceFilter(cfg.attribution)
    rand_filter = RandomCandidateFilter(ratio=cfg.attribution.candidate_ratio)
    rule_filter = RuleBasedKeywordFilter(ratio=cfg.attribution.candidate_ratio)
    topk_filter = TopKExecutionOrderFilter(ratio=cfg.attribution.candidate_ratio)

    predictions = []
    ndcg_scores = []

    for traj, sc in zip(failures, score_results):
        if args.filter == "duotrace":
            ev = dt_filter.filter(traj, sc)
        elif args.filter == "random":
            ev = rand_filter.filter(traj)
        elif args.filter == "rule":
            ev = rule_filter.filter(traj)
        elif args.filter == "topk":
            ev = topk_filter.filter(traj)
        else:
            ev = None

        pred = judge.attribute(traj, evidence=ev)
        predictions.append(pred)
        if traj.multi_cause_relevance:
            ndcg_scores.append(compute_ndcg_at_k(pred.ranked_steps, traj.multi_cause_relevance, k=5))

    report = evaluate_predictions(failures, predictions)
    print(
        f"[{args.judge.upper()} + {args.filter.upper()}] "
        f"Instances={report.num_instances} | "
        f"Agent Acc={report.agent_accuracy:.2f}% | "
        f"Step Acc={report.step_accuracy:.2f}% | "
        f"Tokens={report.total_tokens}"
    )
    if ndcg_scores:
        print(f"Mean nDCG@5: {sum(ndcg_scores) / len(ndcg_scores):.4f}")

    if args.output_jsonl:
        out_path = Path(args.output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for p, sc in zip(predictions, score_results):
                record = {
                    "trajectory_id": p.trajectory_id,
                    "predicted_agent": p.predicted_agent,
                    "predicted_step_id": p.predicted_step_id,
                    "ranked_steps": p.ranked_steps,
                    "duotrace_ranked_nodes": sc.ranked_orig_node_ids(),
                    "reasoning": p.reasoning,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Saved attribution results to: {out_path}")


if __name__ == "__main__":
    main()
