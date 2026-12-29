"""CLI script for offline DUOTRACE training (Section 4.1 - 4.3 & Appendix B)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.config import DuoTraceConfig
from duotrace.data.augmentation import build_augmented_training_set
from duotrace.data.synthetic import generate_synthetic_benchmark
from duotrace.data.trajectory import load_trajectories_jsonl
from duotrace.features.dual_view import DualViewFeatureExtractor
from duotrace.training.trainer import DuoTraceTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DUOTRACE Tree-LSTM VAE detector.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--train-jsonl", type=str, default=None, help="Normal trajectories JSONL file.")
    parser.add_argument("--replay-jsonl", type=str, default=None, help="Outcome-verified replay JSONL file.")
    parser.add_argument("--output-ckpt", type=str, default=str(PROJECT_ROOT / "checkpoints" / "duotrace_vae.pt"))
    parser.add_argument("--semantic-backend", type=str, choices=["auto", "huggingface", "hash"], default=None)
    parser.add_argument(
        "--encoder",
        type=str,
        choices=["tree_lstm", "mlp", "transformer", "tree_transformer", "gat"],
        default=None,
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--beta-kl", type=float, default=None)
    parser.add_argument("--no-replay", action="store_true", help="Ablation: w/o Outcome-Verified Replay")
    parser.add_argument("--no-paths", action="store_true", help="Ablation: w/o Root-to-Node Path Extraction")
    parser.add_argument("--no-structure-view", action="store_true", help="Ablation: w/o Structure View")
    parser.add_argument("--no-semantic-view", action="store_true", help="Ablation: w/o Semantic View")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DuoTraceConfig.from_yaml(args.config)

    if args.semantic_backend:
        cfg.semantic.backend = args.semantic_backend
    if args.encoder:
        cfg.model.encoder_type = args.encoder
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.lr is not None:
        cfg.training.lr = args.lr
    if args.beta_kl is not None:
        cfg.training.beta_kl = args.beta_kl
    if args.no_replay:
        cfg.augmentation.enable_replay = False
    if args.no_paths:
        cfg.augmentation.enable_root_to_node_paths = False
    if args.no_structure_view:
        cfg.model.use_structure_view = False
    if args.no_semantic_view:
        cfg.model.use_semantic_view = False

    if args.train_jsonl:
        seed_normals = load_trajectories_jsonl(args.train_jsonl)
        replays = load_trajectories_jsonl(args.replay_jsonl) if args.replay_jsonl else []
    else:
        print("No --train-jsonl supplied; generating synthetic multi-agent normal & replay trajectories...")
        bench = generate_synthetic_benchmark(seed=cfg.training.seed)
        seed_normals = bench["seed_normals"]
        replays = bench["replays"]

    extractor = DualViewFeatureExtractor(cfg.semantic)
    cfg.model.phi_dim = extractor.phi_dim
    cfg.model.rho_dim = extractor.rho_dim

    augmented_trajs = build_augmented_training_set(
        seed_normal_trajectories=seed_normals,
        replay_trajectories=replays,
        config=cfg.augmentation,
        embed_fn=extractor.embed_texts,
    )
    print(
        f"Constructed {len(augmented_trajs)} augmented training trajectories "
        f"(seed={len(seed_normals)}, replay={len(replays)})."
    )

    train_features = extractor.extract_batch(augmented_trajs)
    trainer = DuoTraceTrainer(cfg)
    trainer.fit(train_features, verbose=True)
    trainer.save_checkpoint(args.output_ckpt)
    print(f"Saved trained DUOTRACE checkpoint to: {args.output_ckpt}")


if __name__ == "__main__":
    main()
