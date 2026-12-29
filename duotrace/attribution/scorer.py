"""Online Anomaly Scoring for DUOTRACE (Section 4.4 Eq. 6, 7, 8 & Appendix B).

Implements:
1. Posterior-mean decoding (sample_latent=False) -> S(v_i) = E_i^{rec} + lambda_t E_i^{tok}
2. Trajectory-level standardization with population std s_T:
       Z(v_i) = (S(v_i) - m_T) / (s_T + epsilon)
3. Parent-relative mutation scoring along invocation edges:
       Delta Z(v_i) = Z(v_i) - Z(pi(v_i))   (0 for root)
4. Final ranking score:
       R(v_i) = Z(v_i) + alpha * max(0, Delta Z(v_i))
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from duotrace.config import AttributionConfig, TrainingConfig
from duotrace.features.dual_view import TrajectoryFeatures
from duotrace.models.vae import DuoTraceVAE
from duotrace.training.trainer import TokenCountScaler, collate_trajectory_features


@dataclass
class TrajectoryScoreResult:
    """Node-level anomaly scores for a single trajectory."""

    trajectory_id: str
    node_ids: list[str]
    orig_node_ids: list[str]
    raw_scores_s: np.ndarray      # S(v_i) (Eq. 6)
    rec_errors: np.ndarray        # E_i^{rec} (Eq. 4)
    tok_nlls: np.ndarray          # E_i^{tok} (Eq. 4)
    norm_scores_z: np.ndarray     # Z(v_i) (Eq. 6)
    delta_z: np.ndarray           # Delta Z(v_i) (Eq. 7)
    ranking_scores_r: np.ndarray  # R(v_i) (Eq. 8)
    candidate_mask: list[bool] | None = None

    def ranked_node_ids(self) -> list[str]:
        """Return eligible tree node IDs sorted by R(v_i) descending."""
        order = np.argsort(-self.ranking_scores_r, kind="mergesort")
        mask = self.candidate_mask
        return [
            self.node_ids[int(i)]
            for i in order
            if mask is None or mask[int(i)]
        ]

    def ranked_orig_node_ids(self) -> list[str]:
        """Return unique eligible original step IDs sorted by max R(v_i) descending."""
        agg: dict[str, float] = {}
        mask = self.candidate_mask
        for idx, (orig_id, score) in enumerate(zip(self.orig_node_ids, self.ranking_scores_r)):
            if orig_id == "__virtual_root__":
                continue
            if mask is not None and not mask[idx]:
                continue
            val = float(score)
            if orig_id not in agg or val > agg[orig_id]:
                agg[orig_id] = val
        return [k for k, _ in sorted(agg.items(), key=lambda kv: -kv[1])]

    def score_map(self) -> dict[str, float]:
        return {nid: float(r) for nid, r in zip(self.node_ids, self.ranking_scores_r)}


class AnomalyScorer:
    """Frozen VAE online anomaly scorer (Section 4.4)."""

    def __init__(
        self,
        model: DuoTraceVAE,
        token_scaler: TokenCountScaler,
        attribution_cfg: AttributionConfig | None = None,
        loss_cfg: TrainingConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.token_scaler = token_scaler
        self.attribution_cfg = attribution_cfg or AttributionConfig()
        self.loss_cfg = loss_cfg or TrainingConfig()
        self.device = device or next(model.parameters()).device
        self.model.eval()

    @torch.no_grad()
    def score_batch(self, features_list: list[TrajectoryFeatures]) -> list[TrajectoryScoreResult]:
        if not features_list:
            return []
        self.model.eval()
        collated = collate_trajectory_features(
            features_list,
            token_scaler=self.token_scaler,
            device=self.device,
        )
        # Decode posterior mean (sample_latent=False, Section 4.4 line 336)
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
            loss_cfg=self.loss_cfg,
            sample_latent=False,
            struct_descriptors=collated.struct_descriptors,
        )

        s_all = out.node_anomaly_score.cpu().numpy().astype(np.float64)
        rec_all = out.node_rec_error.cpu().numpy().astype(np.float64)
        tok_all = out.node_tok_nll.cpu().numpy().astype(np.float64)

        eps = self.attribution_cfg.epsilon
        alpha = self.attribution_cfg.alpha_mutation
        use_struct = self.model.config.use_structure_view

        results: list[TrajectoryScoreResult] = []
        for feat, (start, end) in zip(features_list, collated.node_slices):
            s_vec = s_all[start:end]
            rec_vec = rec_all[start:end]
            tok_vec = tok_all[start:end]

            # Eq. (6): Trajectory-level standardization using population std (ddof=0)
            m_t = float(np.mean(s_vec))
            s_t = float(np.std(s_vec, ddof=0))
            z_vec = (s_vec - m_t) / (s_t + eps)

            # Eq. (7): Parent-relative mutation score Delta Z(v_i) = Z(v_i) - Z(pi(v_i))
            dz_vec = np.zeros_like(z_vec)
            if use_struct:
                for i, p_idx in enumerate(feat.parents):
                    if p_idx == -1 or feat.is_root[i] > 0.5:
                        dz_vec[i] = 0.0
                    else:
                        dz_vec[i] = z_vec[i] - z_vec[p_idx]

            # Eq. (8): R(v_i) = Z(v_i) + alpha * max(0, Delta Z(v_i))
            r_vec = z_vec + alpha * np.maximum(0.0, dz_vec)

            results.append(
                TrajectoryScoreResult(
                    trajectory_id=feat.trajectory_id,
                    node_ids=list(feat.node_ids),
                    orig_node_ids=list(feat.orig_node_ids),
                    raw_scores_s=s_vec.astype(np.float32),
                    rec_errors=rec_vec.astype(np.float32),
                    tok_nlls=tok_vec.astype(np.float32),
                    norm_scores_z=z_vec.astype(np.float32),
                    delta_z=dz_vec.astype(np.float32),
                    ranking_scores_r=r_vec.astype(np.float32),
                    candidate_mask=list(feat.candidate_mask) if feat.candidate_mask is not None else None,
                )
            )
        return results

    def score(self, features: TrajectoryFeatures) -> TrajectoryScoreResult:
        return self.score_batch([features])[0]
