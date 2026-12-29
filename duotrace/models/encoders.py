"""Trajectory Encoders for DUOTRACE (Section 4.3 Eq. 3 & Section 5.5 Table 3).

Primary architecture:
- `ChildSumTreeLSTMEncoder` (Tai et al., 2015): 128-d bottom-up Child-Sum Tree-LSTM
  with height-batched vectorization across batches of trees + exact recursive single-tree mode.

Ablation architectures (Section 5.5 Table 3):
- `MLPEncoder`
- `SequentialTransformerEncoder`
- `TreeTransformerEncoder`
- `GATEncoder`
"""

from __future__ import annotations

import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChildSumTreeLSTMEncoder(nn.Module):
    """Child-Sum Tree-LSTM (Tai et al., 2015) encoding invocation subtrees (Section 4.3 Eq. 3).

    Equations for node v_i with children C(v_i):
        g_tilde_i = sum_{j in C(v_i)} g_j
        i_i       = sigmoid(W_i e_i + U_i g_tilde_i + b_i)
        f_{ij}    = sigmoid(W_f e_i + U_f g_j + b_f),   for j in C(v_i)
        o_i       = sigmoid(W_o e_i + U_o g_tilde_i + b_o)
        u_i       = tanh(W_u e_i + U_u g_tilde_i + b_u)
        c_i       = i_i * u_i + sum_{j in C(v_i)} f_{ij} * c_j
        g_i       = o_i * tanh(c_i)
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        use_structure_view: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_structure_view = use_structure_view

        # Combined input projection for [i, o, u] gates: 3 * hidden_dim
        self.w_iou = nn.Linear(input_dim, 3 * hidden_dim, bias=True)
        self.u_iou = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        # Forget gate projections W_f e_i + U_f g_j + b_f
        self.w_f = nn.Linear(input_dim, hidden_dim, bias=True)
        self.u_f = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward_single_recursive(
        self,
        e: torch.Tensor,
        children: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference node-by-node recursive post-order Child-Sum Tree-LSTM for a single tree."""
        n = e.size(0)
        device = e.device
        dtype = e.dtype
        g_list: list[torch.Tensor | None] = [None] * n
        c_list: list[torch.Tensor | None] = [None] * n

        def _compute(idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            if g_list[idx] is not None and c_list[idx] is not None:
                return g_list[idx], c_list[idx]  # type: ignore[return-value]

            ch_indices = children[idx] if self.use_structure_view else []
            e_i = e[idx]  # (D,)
            if not ch_indices:
                g_tilde = torch.zeros(self.hidden_dim, device=device, dtype=dtype)
                iou = self.w_iou(e_i) + self.u_iou(g_tilde)
                i_gate, o_gate, u_cand = torch.chunk(iou, 3, dim=-1)
                i_gate = torch.sigmoid(i_gate)
                o_gate = torch.sigmoid(o_gate)
                u_cand = torch.tanh(u_cand)
                c_i = i_gate * u_cand
                g_i = o_gate * torch.tanh(c_i)
            else:
                ch_g_tensors = []
                ch_c_tensors = []
                for ch in ch_indices:
                    g_ch, c_ch = _compute(ch)
                    ch_g_tensors.append(g_ch)
                    ch_c_tensors.append(c_ch)
                ch_g = torch.stack(ch_g_tensors, dim=0)  # (K, H)
                ch_c = torch.stack(ch_c_tensors, dim=0)  # (K, H)
                g_tilde = ch_g.sum(dim=0)

                iou = self.w_iou(e_i) + self.u_iou(g_tilde)
                i_gate, o_gate, u_cand = torch.chunk(iou, 3, dim=-1)
                i_gate = torch.sigmoid(i_gate)
                o_gate = torch.sigmoid(o_gate)
                u_cand = torch.tanh(u_cand)

                # f_{ij} = sigmoid(W_f e_i + b_f + U_f g_j)
                f_ij = torch.sigmoid(self.w_f(e_i).unsqueeze(0) + self.u_f(ch_g))
                fc_sum = (f_ij * ch_c).sum(dim=0)
                c_i = i_gate * u_cand + fc_sum
                g_i = o_gate * torch.tanh(c_i)

            g_list[idx] = g_i
            c_list[idx] = c_i
            return g_i, c_i

        for node_idx in range(n):
            if g_list[node_idx] is None:
                _compute(node_idx)

        return torch.stack(g_list, dim=0), torch.stack(c_list, dim=0)  # type: ignore[arg-type]

    def forward(
        self,
        e_flat: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        """Height-batched vectorized Child-Sum Tree-LSTM over a batch of trees.

        Args:
            e_flat: Concatenated node inputs across all trees in batch, shape (M_total, input_dim).
            batch_children: Per-tree local children adjacency lists.
            batch_heights: Per-tree bottom-up subtree heights (0 for leaves).

        Returns:
            g_flat: Hidden representations g_i for all nodes in batch, shape (M_total, hidden_dim).
        """
        total_nodes = e_flat.size(0)
        device = e_flat.device
        dtype = e_flat.dtype

        if not self.use_structure_view:
            # w/o Structure View: all nodes encoded without child state aggregation
            g_tilde = torch.zeros((total_nodes, self.hidden_dim), device=device, dtype=dtype)
            iou = self.w_iou(e_flat) + self.u_iou(g_tilde)
            i_gate, o_gate, u_cand = torch.chunk(iou, 3, dim=-1)
            c_all = torch.sigmoid(i_gate) * torch.tanh(u_cand)
            g_all = torch.sigmoid(o_gate) * torch.tanh(c_all)
            return g_all

        # Flatten global node heights and global parent->child edges grouped by parent height
        global_heights: list[int] = []
        edges_by_height: dict[int, tuple[list[int], list[int]]] = {}
        nodes_by_height: dict[int, list[int]] = {}
        offset = 0
        max_height = 0

        for children, heights in zip(batch_children, batch_heights):
            n_tree = len(heights)
            for local_i, h_val in enumerate(heights):
                global_i = offset + local_i
                global_heights.append(h_val)
                if h_val > max_height:
                    max_height = h_val
                nodes_by_height.setdefault(h_val, []).append(global_i)
                if children[local_i]:
                    p_list, c_list = edges_by_height.setdefault(h_val, ([], []))
                    for local_ch in children[local_i]:
                        p_list.append(global_i)
                        c_list.append(offset + local_ch)
            offset += n_tree

        # Precompute W_iou(e) and W_f(e) for all nodes in one batched GEMM
        w_iou_all = self.w_iou(e_flat)  # (M, 3H)
        w_f_all = self.w_f(e_flat)      # (M, H)

        g_out = torch.zeros((total_nodes, self.hidden_dim), device=device, dtype=dtype)
        c_out = torch.zeros((total_nodes, self.hidden_dim), device=device, dtype=dtype)

        for h in range(max_height + 1):
            level_nodes = nodes_by_height.get(h)
            if not level_nodes:
                continue
            idx_tensor = torch.tensor(level_nodes, dtype=torch.long, device=device)
            num_level = idx_tensor.size(0)

            if h == 0 or h not in edges_by_height:
                iou = w_iou_all.index_select(0, idx_tensor)
                i_gate, o_gate, u_cand = torch.chunk(iou, 3, dim=-1)
                c_level = torch.sigmoid(i_gate) * torch.tanh(u_cand)
                g_level = torch.sigmoid(o_gate) * torch.tanh(c_level)
            else:
                p_globals, ch_globals = edges_by_height[h]
                # Map global parent index -> local index in [0, num_level)
                global_to_local = {g_idx: pos for pos, g_idx in enumerate(level_nodes)}
                p_local = torch.tensor(
                    [global_to_local[p] for p in p_globals],
                    dtype=torch.long,
                    device=device,
                )
                p_global_t = torch.tensor(p_globals, dtype=torch.long, device=device)
                ch_global_t = torch.tensor(ch_globals, dtype=torch.long, device=device)

                ch_g = g_out.index_select(0, ch_global_t)  # (E_h, H)
                ch_c = c_out.index_select(0, ch_global_t)  # (E_h, H)

                g_tilde = torch.zeros((num_level, self.hidden_dim), device=device, dtype=dtype)
                g_tilde.index_add_(0, p_local, ch_g)

                iou = w_iou_all.index_select(0, idx_tensor) + self.u_iou(g_tilde)
                i_gate, o_gate, u_cand = torch.chunk(iou, 3, dim=-1)

                f_ij = torch.sigmoid(w_f_all.index_select(0, p_global_t) + self.u_f(ch_g))
                fc_sum = torch.zeros((num_level, self.hidden_dim), device=device, dtype=dtype)
                fc_sum.index_add_(0, p_local, f_ij * ch_c)

                c_level = torch.sigmoid(i_gate) * torch.tanh(u_cand) + fc_sum
                g_level = torch.sigmoid(o_gate) * torch.tanh(c_level)

            # Out-of-place scatter clone safety for autograd across levels
            g_out = g_out.index_copy(0, idx_tensor, g_level)
            c_out = c_out.index_copy(0, idx_tensor, c_level)

        return g_out


class MLPEncoder(nn.Module):
    """Flat MLP node encoder baseline (Section 5.5 Table 3)."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        e_flat: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        return self.net(e_flat)


class SequentialTransformerEncoder(nn.Module):
    """Sequential Transformer encoder over chronological execution order (Section 5.5 Table 3)."""

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.hidden_dim = hidden_dim

    def _sinusoidal_pe(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pe = torch.zeros(length, self.hidden_dim, device=device, dtype=dtype)
        pos = torch.arange(0, length, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.hidden_dim, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / self.hidden_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(
        self,
        e_flat: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        h_in = self.in_proj(e_flat)
        outputs: list[torch.Tensor] = []
        offset = 0
        for heights in batch_heights:
            n = len(heights)
            seq = h_in[offset : offset + n] + self._sinusoidal_pe(n, h_in.device, h_in.dtype)
            out = self.encoder(seq.unsqueeze(0)).squeeze(0)
            outputs.append(out)
            offset += n
        return torch.cat(outputs, dim=0)


class TreeTransformerEncoder(nn.Module):
    """Structure-aware Tree-Transformer with invocation neighborhood attention bias (Table 3)."""

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.height_emb = nn.Embedding(128, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(
        self,
        e_flat: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        h_in = self.in_proj(e_flat)
        outputs: list[torch.Tensor] = []
        offset = 0
        for children, heights in zip(batch_children, batch_heights):
            n = len(heights)
            h_clamped = torch.tensor(
                [min(127, h) for h in heights], dtype=torch.long, device=h_in.device
            )
            seq = h_in[offset : offset + n] + self.height_emb(h_clamped)
            # Soft additive tree bias: 0.0 for self/parent/child/2-hop, -2.0 for distant branches
            adj = torch.eye(n, device=h_in.device, dtype=h_in.dtype)
            for u, ch_list in enumerate(children):
                for v in ch_list:
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
            two_hop = (adj @ adj) > 0
            attn_bias = torch.where(
                two_hop,
                torch.zeros_like(adj),
                torch.full_like(adj, -2.0),
            )
            out = self.encoder(seq.unsqueeze(0), mask=attn_bias).squeeze(0)
            outputs.append(out)
            offset += n
        return torch.cat(outputs, dim=0)


class _GATLayer(nn.Module):
    """Single-head / multi-head Graph Attention layer over invocation edges."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert out_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), adj_mask: (N, N) boolean
        n = x.size(0)
        h = self.lin(x).view(n, self.num_heads, self.head_dim)  # (N, K, D)
        e_src = (h * self.att_src).sum(dim=-1)  # (N, K)
        e_dst = (h * self.att_dst).sum(dim=-1)  # (N, K)
        scores = F.leaky_relu(e_src.unsqueeze(1) + e_dst.unsqueeze(0), negative_slope=0.2)  # (N, N, K)
        mask_3d = adj_mask.unsqueeze(-1)
        scores = scores.masked_fill(~mask_3d, float("-inf"))
        alpha = torch.softmax(scores, dim=1)  # (N, N, K)
        out = torch.einsum("ijk,jkd->ikd", alpha, h).reshape(n, -1) + self.bias
        return F.elu(out)


class GATEncoder(nn.Module):
    """Graph Attention Network encoder over invocation topology (Section 5.5 Table 3)."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.gat1 = _GATLayer(input_dim, hidden_dim, num_heads=4)
        self.gat2 = _GATLayer(hidden_dim, hidden_dim, num_heads=4)

    def forward(
        self,
        e_flat: torch.Tensor,
        batch_children: Sequence[Sequence[Sequence[int]]],
        batch_heights: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        offset = 0
        for children, heights in zip(batch_children, batch_heights):
            n = len(heights)
            x = e_flat[offset : offset + n]
            adj = torch.eye(n, dtype=torch.bool, device=x.device)
            for u, ch_list in enumerate(children):
                for v in ch_list:
                    adj[u, v] = True
                    adj[v, u] = True
            h1 = self.gat1(x, adj)
            h2 = self.gat2(h1, adj)
            outputs.append(h2)
            offset += n
        return torch.cat(outputs, dim=0)


def build_encoder(
    encoder_type: str,
    input_dim: int = 128,
    hidden_dim: int = 128,
    use_structure_view: bool = True,
) -> nn.Module:
    name = encoder_type.lower().strip()
    if name == "tree_lstm":
        return ChildSumTreeLSTMEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            use_structure_view=use_structure_view,
        )
    if name == "mlp":
        return MLPEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
    if name == "transformer":
        return SequentialTransformerEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
    if name == "tree_transformer":
        return TreeTransformerEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
    if name == "gat":
        return GATEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
    raise ValueError(
        f"Unknown encoder_type '{encoder_type}'. Expected one of: "
        "tree_lstm, mlp, transformer, tree_transformer, gat."
    )
