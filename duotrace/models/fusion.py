"""Semantic Fusion module (Section 4.2 Eq. 2 & Appendix B)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SemanticFusion(nn.Module):
    """Fuses contextual semantic relations with functional role embeddings (Eq. 2).

    Formulation:
        h_i^{sem} = W_f [ P_s(s_i) (+) P_q(q_i) (+) P_r(r_i) ] + b_f
        e_i       = W_{in} [ h_{a_i} (+) h_{o_i} (+) h_i^{sem} ] + b_{in}

    When `use_semantic_view=False` (Table 2 ablation `w/o Semantic View`), replaces
    semantic vectors with structural node descriptors [is_root, out_degree, height, log_tokens].
    """

    def __init__(
        self,
        phi_dim: int = 384,
        rho_dim: int = 384,
        proj_dim: int = 128,
        sem_fusion_dim: int = 128,
        node_input_dim: int = 128,
        use_semantic_view: bool = True,
    ) -> None:
        super().__init__()
        self.phi_dim = phi_dim
        self.rho_dim = rho_dim
        self.use_semantic_view = use_semantic_view

        # Learned affine projections P_s, P_q, P_r (Eq. 2)
        self.p_s = nn.Linear(phi_dim, proj_dim, bias=True)
        self.p_q = nn.Linear(rho_dim, proj_dim, bias=True)
        self.p_r = nn.Linear(rho_dim, proj_dim, bias=True)

        # Contextual fusion W_f, b_f
        self.w_f = nn.Linear(3 * proj_dim, sem_fusion_dim, bias=True)

        # Node input projection W_{in}, b_{in} -> 128-d (Appendix B)
        self.w_in = nn.Linear(2 * phi_dim + sem_fusion_dim, node_input_dim, bias=True)

        # Structural-only projection instantiated only in `w/o Semantic View` ablation
        # so the full model keeps the exact 757,890 trainable parameters (Appendix E).
        self.struct_only_proj: nn.Module | None = (
            None
            if use_semantic_view
            else nn.Sequential(
                nn.Linear(4, node_input_dim),
                nn.ReLU(),
                nn.Linear(node_input_dim, node_input_dim),
            )
        )

    def forward(
        self,
        h_agent: torch.Tensor,
        h_operator: torch.Tensor,
        s_content: torch.Tensor,
        q_task: torch.Tensor,
        r_history: torch.Tensor,
        struct_descriptors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute 128-dimensional fused node input e_i of shape (M, node_input_dim)."""
        if not self.use_semantic_view:
            if struct_descriptors is None:
                struct_descriptors = torch.zeros(
                    (h_agent.size(0), 4),
                    dtype=h_agent.dtype,
                    device=h_agent.device,
                )
            return self.struct_only_proj(struct_descriptors)

        ps = self.p_s(s_content)
        pq = self.p_q(q_task)
        pr = self.p_r(r_history)
        h_sem = self.w_f(torch.cat([ps, pq, pr], dim=-1))
        e_i = self.w_in(torch.cat([h_agent, h_operator, h_sem], dim=-1))
        return e_i
