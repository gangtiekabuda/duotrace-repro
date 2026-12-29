"""Configuration dataclasses for DUOTRACE (Section 4 & Appendix B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class SemanticConfig:
    """Dual-view semantic feature extractor configuration (Section 4.2 & Appendices C, E)."""

    backend: str = "auto"  # "huggingface", "hash", or "auto"
    phi_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    rho_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    phi_dim: int = 384
    rho_dim: int = 384
    normalize_embeddings: bool = True
    max_length: int = 512
    device: str = "auto"


@dataclass
class AugmentationConfig:
    """Offline normal data construction configuration (Section 4.1)."""

    enable_replay: bool = True
    enable_root_to_node_paths: bool = True
    struct_sim_threshold: float = 0.90
    content_sim_threshold: float = 0.92
    include_single_root_path: bool = False
    max_paths_per_trajectory: int = 12


@dataclass
class ModelConfig:
    """Tree-LSTM VAE architecture hyperparameters (Section 4.2, 4.3 & Appendices C, E)."""

    encoder_type: str = "tree_lstm"  # "tree_lstm", "mlp", "transformer", "tree_transformer", "gat"
    phi_dim: int = 384
    rho_dim: int = 384
    proj_dim: int = 128
    sem_fusion_dim: int = 128
    node_input_dim: int = 128  # Appendix C: projected to 128-d node input e_i
    hidden_dim: int = 128      # Appendix C: 128-d Child-Sum Tree-LSTM hidden states
    latent_dim: int = 64       # Appendix C: 64-d diagonal Gaussian posterior
    decoder_hidden_dim: int = 128  # Matches exact 757,890 trainable parameters (Appendix E)
    use_structure_view: bool = True
    use_semantic_view: bool = True


@dataclass
class TrainingConfig:
    """Offline VAE training hyperparameters (Section 4.3 & Appendix C)."""

    lr: float = 2e-3           # Appendix C: Adam initialized to 2 x 10^-3
    epochs: int = 50           # Appendix C: trained for 50 epochs across all datasets
    batch_size: int = 32       # Appendix C: batch size 32
    beta_kl: float = 0.01      # Appendix C: constant KL weight beta = 0.01
    lambda_agent: float = 1.0
    lambda_operator: float = 1.0
    lambda_content: float = 1.0
    lambda_query: float = 1.0
    lambda_history: float = 1.0
    lambda_token: float = 0.94  # Appendix C: token-loss weight lambda_t = 0.94
    feature_loss_reduction: str = "mean"  # "mean" (MSE per feature block) or "sum"
    token_transform: str = "log1p_zscore"  # "log1p_zscore", "log1p", "zscore", or "raw"
    grad_clip_norm: float = 5.0
    seed: int = 42
    device: str = "auto"


@dataclass
class AttributionConfig:
    """Online anomaly scoring and candidate filtering settings (Section 4.4 & Appendix C)."""

    alpha_mutation: float = 0.41  # Appendix C: alpha = 0.41 in Eq. (8)
    candidate_ratio: float = 0.20  # Section 3.1 & 5.8: K = ceil(0.2 * N)
    epsilon: float = 1e-8         # Eq. (6): numerical stability constant
    expand_context: bool = True   # Retain parent, candidate itself, and direct children


@dataclass
class DuoTraceConfig:
    """Top-level configuration container for DUOTRACE."""

    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DuoTraceConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        sem_cfg = SemanticConfig(**raw.get("semantic", {}))
        aug_cfg = AugmentationConfig(**raw.get("augmentation", {}))
        mod_dict = dict(raw.get("model", {}))
        mod_dict.setdefault("phi_dim", sem_cfg.phi_dim)
        mod_dict.setdefault("rho_dim", sem_cfg.rho_dim)
        mod_cfg = ModelConfig(**mod_dict)
        trn_cfg = TrainingConfig(**raw.get("training", {}))
        att_cfg = AttributionConfig(**raw.get("attribution", {}))
        return cls(
            semantic=sem_cfg,
            augmentation=aug_cfg,
            model=mod_cfg,
            training=trn_cfg,
            attribution=att_cfg,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
