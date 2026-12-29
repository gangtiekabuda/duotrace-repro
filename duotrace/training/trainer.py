"""Offline training pipeline for DUOTRACE (Section 4.3 & Appendix B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any
import numpy as np
import torch

from duotrace.config import DuoTraceConfig, TrainingConfig
from duotrace.features.dual_view import TrajectoryFeatures
from duotrace.models.vae import DuoTraceVAE


@dataclass
class TokenCountScaler:
    """Preprocessor for per-node token consumption y_{t_i}."""

    mode: str = "log1p_zscore"
    mean: float = 0.0
    std: float = 1.0

    def fit(self, features_list: list[TrajectoryFeatures]) -> "TokenCountScaler":
        if not features_list:
            return self
        raw = np.concatenate([f.token_counts for f in features_list], axis=0).astype(np.float64)
        if self.mode == "log1p_zscore":
            vals = np.log1p(np.maximum(raw, 0.0))
            self.mean = float(np.mean(vals))
            self.std = float(max(np.std(vals), 1e-6))
        elif self.mode == "zscore":
            self.mean = float(np.mean(raw))
            self.std = float(max(np.std(raw), 1e-6))
        else:
            self.mean = 0.0
            self.std = 1.0
        return self

    def transform(self, token_counts: np.ndarray) -> np.ndarray:
        arr = token_counts.astype(np.float32)
        if self.mode == "log1p_zscore":
            vals = np.log1p(np.maximum(arr, 0.0))
            return ((vals - self.mean) / self.std).astype(np.float32)
        if self.mode == "log1p":
            return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)
        if self.mode == "zscore":
            return ((arr - self.mean) / self.std).astype(np.float32)
        return arr

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenCountScaler":
        return cls(
            mode=str(data.get("mode", "log1p_zscore")),
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
        )


@dataclass
class CollateBatch:
    """Collated mini-batch of tree trajectories ready for DuoTraceVAE."""

    h_agent: torch.Tensor
    h_operator: torch.Tensor
    s_content: torch.Tensor
    q_task: torch.Tensor
    r_history: torch.Tensor
    y_token: torch.Tensor
    is_root: torch.Tensor
    struct_descriptors: torch.Tensor
    batch_children: list[list[list[int]]]
    batch_heights: list[list[int]]
    node_slices: list[tuple[int, int]]


def collate_trajectory_features(
    items: list[TrajectoryFeatures],
    token_scaler: TokenCountScaler,
    device: torch.device,
) -> CollateBatch:
    """Concatenate variable-size trajectory trees into a single height-batched tensor pack."""
    h_agent = np.concatenate([f.h_agent for f in items], axis=0)
    h_operator = np.concatenate([f.h_operator for f in items], axis=0)
    s_content = np.concatenate([f.s_content for f in items], axis=0)
    q_task = np.concatenate([f.q_task for f in items], axis=0)
    r_history = np.concatenate([f.r_history for f in items], axis=0)
    y_token = np.concatenate([token_scaler.transform(f.token_counts) for f in items], axis=0)
    is_root = np.concatenate([f.is_root for f in items], axis=0)

    # Structural descriptors used only in `w/o Semantic View` ablation
    struct_rows: list[np.ndarray] = []
    batch_children: list[list[list[int]]] = []
    batch_heights: list[list[int]] = []
    node_slices: list[tuple[int, int]] = []
    offset = 0

    for f in items:
        n = f.num_nodes
        out_deg = np.array([len(ch) for ch in f.children], dtype=np.float32)
        heights_arr = np.array(f.heights, dtype=np.float32)
        log_tok = np.log1p(np.maximum(f.token_counts, 0.0)).astype(np.float32)
        desc = np.stack([f.is_root, out_deg, heights_arr, log_tok], axis=-1)
        struct_rows.append(desc)
        batch_children.append(f.children)
        batch_heights.append(f.heights)
        node_slices.append((offset, offset + n))
        offset += n

    struct_descriptors = np.concatenate(struct_rows, axis=0)

    return CollateBatch(
        h_agent=torch.from_numpy(h_agent).to(device),
        h_operator=torch.from_numpy(h_operator).to(device),
        s_content=torch.from_numpy(s_content).to(device),
        q_task=torch.from_numpy(q_task).to(device),
        r_history=torch.from_numpy(r_history).to(device),
        y_token=torch.from_numpy(y_token).to(device),
        is_root=torch.from_numpy(is_root).to(device),
        struct_descriptors=torch.from_numpy(struct_descriptors).to(device),
        batch_children=batch_children,
        batch_heights=batch_heights,
        node_slices=node_slices,
    )


class DuoTraceTrainer:
    """Trains DuoTraceVAE end-to-end on augmented normal execution trajectories.

    Default hyperparameters match Appendix B:
    - Optimizer: Adam (lr = 2e-3)
    - Epochs: 50
    - KL weight beta = 0.01
    """

    def __init__(self, config: DuoTraceConfig | None = None) -> None:
        self.config = config or DuoTraceConfig()
        tcfg = self.config.training
        self._set_seed(tcfg.seed)

        if tcfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(tcfg.device)

        self.model = DuoTraceVAE(self.config.model).to(self.device)
        self.token_scaler = TokenCountScaler(mode=tcfg.token_transform)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def fit(
        self,
        train_features: list[TrajectoryFeatures],
        verbose: bool = True,
    ) -> list[dict[str, float]]:
        """Train DuoTraceVAE on extracted normal trajectory features."""
        if not train_features:
            raise ValueError("train_features cannot be empty.")

        tcfg: TrainingConfig = self.config.training
        self.token_scaler.fit(train_features)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=tcfg.lr)
        rng = random.Random(tcfg.seed)
        history: list[dict[str, float]] = []

        self.model.train()
        indices = list(range(len(train_features)))

        for epoch in range(1, tcfg.epochs + 1):
            rng.shuffle(indices)
            epoch_stats: dict[str, float] = {}
            total_nodes = 0

            for start in range(0, len(indices), tcfg.batch_size):
                batch_idx = indices[start : start + tcfg.batch_size]
                batch_items = [train_features[i] for i in batch_idx]
                collated = collate_trajectory_features(
                    batch_items,
                    token_scaler=self.token_scaler,
                    device=self.device,
                )
                num_batch_nodes = int(collated.h_agent.size(0))

                optimizer.zero_grad()
                out = self.model(
                    h_agent=collated.h_agent,
                    h_operator=collated.h_operator,
                    s_content=collated.s_content,
                    q_task=collated.q_task,
                    r_history=collated.r_history,
                    y_token=collated.y_token,
                    is_root=collated.is_root,
                    batch_children=collated.batch_children,
                    batch_heights=collated.batch_heights,
                    loss_cfg=tcfg,
                    sample_latent=True,
                    struct_descriptors=collated.struct_descriptors,
                )
                out.total_loss.backward()
                if tcfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), tcfg.grad_clip_norm)
                optimizer.step()

                for k, val in out.loss_breakdown.items():
                    epoch_stats[k] = epoch_stats.get(k, 0.0) + val * num_batch_nodes
                total_nodes += num_batch_nodes

            averaged = {k: v / max(1, total_nodes) for k, v in epoch_stats.items()}
            averaged["epoch"] = float(epoch)
            history.append(averaged)

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == tcfg.epochs):
                print(
                    f"[Epoch {epoch:02d}/{tcfg.epochs:02d}] "
                    f"L_train={averaged['total']:.4f} | "
                    f"E_rec={averaged['rec_total']:.4f} | "
                    f"E_tok={averaged['token_nll']:.4f} | "
                    f"KL={averaged['kl']:.4f}"
                )

        self.model.eval()
        return history

    def save_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.to_dict(),
            "token_scaler": self.token_scaler.to_dict(),
            "model_state_dict": self.model.state_dict(),
        }
        torch.save(payload, ckpt_path)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "auto") -> "DuoTraceTrainer":
        raw = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg_dict = raw["config"]
        from duotrace.config import (
            AttributionConfig,
            AugmentationConfig,
            ModelConfig,
            SemanticConfig,
            TrainingConfig,
        )

        cfg = DuoTraceConfig(
            semantic=SemanticConfig(**cfg_dict["semantic"]),
            augmentation=AugmentationConfig(**cfg_dict["augmentation"]),
            model=ModelConfig(**cfg_dict["model"]),
            training=TrainingConfig(**{**cfg_dict["training"], "device": device}),
            attribution=AttributionConfig(**cfg_dict["attribution"]),
        )
        trainer = cls(cfg)
        trainer.token_scaler = TokenCountScaler.from_dict(raw["token_scaler"])
        trainer.model.load_state_dict(raw["model_state_dict"])
        trainer.model.eval()
        return trainer
