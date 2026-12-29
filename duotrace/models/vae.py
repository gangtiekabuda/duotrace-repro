"""DUOTRACE Tree-LSTM Multi-Objective Variational Autoencoder (Section 4.3 & Appendix B)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from duotrace.config import ModelConfig, TrainingConfig
from duotrace.models.encoders import build_encoder
from duotrace.models.fusion import SemanticFusion


LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class VAEForwardOutput:
    """Outputs and per-node losses from DuoTraceVAE."""

    mu_z: torch.Tensor               # (M, latent_dim)
    logvar_z: torch.Tensor           # (M, latent_dim)
    z: torch.Tensor                  # (M, latent_dim)
    recon_agent: torch.Tensor        # (M, phi_dim)
    recon_operator: torch.Tensor     # (M, phi_dim)
    recon_content: torch.Tensor      # (M, phi_dim)
    recon_query: torch.Tensor        # (M, rho_dim)
    recon_history: torch.Tensor      # (M, rho_dim)
    mu_token: torch.Tensor           # (M,)
    logvar_token: torch.Tensor       # (M,)
    node_rec_error: torch.Tensor     # (M,) E_i^{rec} (Eq. 4)
    node_tok_nll: torch.Tensor       # (M,) E_i^{tok} (Eq. 4)
    node_kl: torch.Tensor            # (M,) D_KL(q_theta(z_i|g_i) || N(0, I))
    node_anomaly_score: torch.Tensor # (M,) S(v_i) = E_i^{rec} + lambda_t E_i^{tok} (Eq. 6)
    total_loss: torch.Tensor         # scalar L_{train} averaged over nodes (Eq. 5)
    loss_breakdown: dict[str, float]


def _make_recon_head(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """MLP reconstruction head with ReLU activations (Appendix B lines 907-910)."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class DuoTraceVAE(nn.Module):
    """Dual-view Tree-LSTM VAE for learning normal multi-agent execution patterns.

    Architecture (Section 4.2, 4.3 & Appendix B):
    - SemanticFusion -> 128-d node representation e_i
    - Child-Sum Tree-LSTM (or ablation encoder) -> 128-d hidden state g_i
    - Diagonal Gaussian posterior q_theta(z_i | g_i) -> 64-d latent z_i
    - ReLU MLP decoder heads reconstructing 5 semantic blocks:
        (h_{a_i}, h_{o_i}, s_i, q_i, r_i), excluding r_i for the root node!
    - Separate Gaussian prediction head outputting (mu_{t_i}, log sigma^2_{t_i})
      for per-node token consumption y_{t_i}.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config

        self.fusion = SemanticFusion(
            phi_dim=c.phi_dim,
            rho_dim=c.rho_dim,
            proj_dim=c.proj_dim,
            sem_fusion_dim=c.sem_fusion_dim,
            node_input_dim=c.node_input_dim,
            use_semantic_view=c.use_semantic_view,
        )
        self.encoder = build_encoder(
            encoder_type=c.encoder_type,
            input_dim=c.node_input_dim,
            hidden_dim=c.hidden_dim,
            use_structure_view=c.use_structure_view,
        )

        # Variational posterior q_theta(z_i | g_i) -> 64-d mean and log-variance
        self.mu_proj = nn.Linear(c.hidden_dim, c.latent_dim)
        self.logvar_proj = nn.Linear(c.hidden_dim, c.latent_dim)

        # Five separate 2-layer ReLU MLP heads (latent_dim -> decoder_hidden_dim -> target_dim)
        # matching Appendix C & exact 757,890 trainable parameters in Appendix E.
        self.head_agent = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, c.phi_dim)
        self.head_operator = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, c.phi_dim)
        self.head_content = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, c.phi_dim)
        self.head_query = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, c.rho_dim)
        self.head_history = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, c.rho_dim)

        # Separate 2-layer ReLU token-consumption Gaussian head outputting (mu_{t_i}, log sigma^2_{t_i})
        self.token_head = _make_recon_head(c.latent_dim, c.decoder_hidden_dim, 2)

    @staticmethod
    def _feature_error(
        target: torch.Tensor,
        pred: torch.Tensor,
        reduction: str = "sum",
    ) -> torch.Tensor:
        sq = F.mse_loss(pred, target, reduction="none")
        if reduction == "mean":
            return sq.mean(dim=-1)
        return sq.sum(dim=-1)

    def forward(
        self,
        h_agent: torch.Tensor,
        h_operator: torch.Tensor,
        s_content: torch.Tensor,
        q_task: torch.Tensor,
        r_history: torch.Tensor,
        y_token: torch.Tensor,
        is_root: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
        loss_cfg: TrainingConfig | None = None,
        sample_latent: bool = True,
        struct_descriptors: torch.Tensor | None = None,
    ) -> VAEForwardOutput:
        """Run encoding, latent sampling/posterior-mean selection, decoding, and loss computation.

        Args:
            sample_latent: True during offline training (Eq. 5); False at online inference
                to decode posterior mean mu_z directly (Section 4.4 line 336 & Appendix B line 928).
        """
        lcfg = loss_cfg or TrainingConfig()

        # 1. Semantic Fusion -> e_i (M, 128)
        e_flat = self.fusion(
            h_agent=h_agent,
            h_operator=h_operator,
            s_content=s_content,
            q_task=q_task,
            r_history=r_history,
            struct_descriptors=struct_descriptors,
        )

        # 2. Structural Encoding via Child-Sum Tree-LSTM -> g_i (M, 128)
        g_flat = self.encoder(
            e_flat=e_flat,
            batch_children=batch_children,
            batch_heights=batch_heights,
        )

        # 3. Variational Posterior q_theta(z_i | g_i)
        mu_z = self.mu_proj(g_flat)
        logvar_z = torch.clamp(self.logvar_proj(g_flat), min=-10.0, max=10.0)

        if sample_latent and lcfg.beta_kl > 0.0:
            std_z = torch.exp(0.5 * logvar_z)
            eps = torch.randn_like(std_z)
            z = mu_z + std_z * eps
        else:
            # Inference (or deterministic AE ablation w/o KL Diverg.) uses posterior mean
            z = mu_z

        # 4. Multi-Objective Reconstruction
        recon_agent = self.head_agent(z)
        recon_operator = self.head_operator(z)
        recon_content = self.head_content(z)
        recon_query = self.head_query(z)
        recon_history = self.head_history(z)

        tok_params = self.token_head(z)
        mu_token = tok_params[:, 0]
        logvar_token = torch.clamp(tok_params[:, 1], min=-6.0, max=8.0)

        # 5. Per-Node Reconstruction Errors (Eq. 4)
        red = lcfg.feature_loss_reduction
        err_agent = self._feature_error(h_agent, recon_agent, reduction=red)
        err_op = self._feature_error(h_operator, recon_operator, reduction=red)
        err_content = self._feature_error(s_content, recon_content, reduction=red)
        err_query = self._feature_error(q_task, recon_query, reduction=red)
        err_history = self._feature_error(r_history, recon_history, reduction=red)

        # Exclude r_i for the root node (Section 4.3 Eq. 4 line 322 & Appendix B line 914)
        non_root_mask = (1.0 - is_root.float()).clamp(min=0.0, max=1.0)
        masked_err_history = err_history * non_root_mask

        node_rec_error = (
            lcfg.lambda_agent * err_agent
            + lcfg.lambda_operator * err_op
            + lcfg.lambda_content * err_content
            + lcfg.lambda_query * err_query
            + lcfg.lambda_history * masked_err_history
        )

        # Gaussian Negative Log-Likelihood for per-node token count y_{t_i} (Eq. 4)
        var_token = torch.exp(logvar_token)
        node_tok_nll = 0.5 * (LOG_2PI + logvar_token + ((y_token - mu_token) ** 2) / var_token)

        # KL divergence D_KL(q_theta(z_i | g_i) || N(0, I))
        node_kl = -0.5 * torch.sum(1.0 + logvar_z - mu_z.pow(2) - logvar_z.exp(), dim=-1)

        # Combined anomaly score S(v_i) = E_i^{rec} + lambda_t E_i^{tok} (Eq. 6)
        node_anomaly_score = node_rec_error + lcfg.lambda_token * node_tok_nll

        # Total ELBO training objective averaged over normal training nodes (Eq. 5)
        node_total = node_anomaly_score + lcfg.beta_kl * node_kl
        total_loss = node_total.mean()

        breakdown = {
            "total": float(total_loss.detach().item()),
            "rec_total": float(node_rec_error.mean().detach().item()),
            "agent_mse": float(err_agent.mean().detach().item()),
            "operator_mse": float(err_op.mean().detach().item()),
            "content_mse": float(err_content.mean().detach().item()),
            "query_mse": float(err_query.mean().detach().item()),
            "history_mse": float(masked_err_history.mean().detach().item()),
            "token_nll": float(node_tok_nll.mean().detach().item()),
            "kl": float(node_kl.mean().detach().item()),
        }

        return VAEForwardOutput(
            mu_z=mu_z,
            logvar_z=logvar_z,
            z=z,
            recon_agent=recon_agent,
            recon_operator=recon_operator,
            recon_content=recon_content,
            recon_query=recon_query,
            recon_history=recon_history,
            mu_token=mu_token,
            logvar_token=logvar_token,
            node_rec_error=node_rec_error,
            node_tok_nll=node_tok_nll,
            node_kl=node_kl,
            node_anomaly_score=node_anomaly_score,
            total_loss=total_loss,
            loss_breakdown=breakdown,
        )
