"""Comprehensive unit tests verifying DUOTRACE mathematical equations and components."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.attribution.filter import DuoTraceFilter, compute_budget_k
from duotrace.attribution.scorer import AnomalyScorer
from duotrace.config import DuoTraceConfig, ModelConfig, SemanticConfig, TrainingConfig
from duotrace.data.augmentation import (
    build_augmented_training_set,
    consolidate_near_duplicates,
    extract_root_to_node_paths,
)
from duotrace.data.synthetic import generate_synthetic_benchmark
from duotrace.data.trajectory import StepNode, Trajectory, structural_unroll
from duotrace.evaluation.metrics import compute_ndcg_at_k, compute_recall_at_ratio
from duotrace.features.dual_view import DualViewFeatureExtractor, apply_partial_semantic_mask
from duotrace.models.encoders import ChildSumTreeLSTMEncoder
from duotrace.models.vae import DuoTraceVAE
from duotrace.training.trainer import DuoTraceTrainer, TokenCountScaler, collate_trajectory_features


class TestDuoTracePaperReproduction(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        self.sem_cfg = SemanticConfig(backend="hash", phi_dim=384, rho_dim=384)
        self.extractor = DualViewFeatureExtractor(self.sem_cfg)

    def _sample_tree(self) -> Trajectory:
        nodes = [
            StepNode("v0", "Orchestrator", "plan", "Root plan step", 100.0, 0),
            StepNode("v1", "Retriever", "search", "Search docs", 150.0, 1),
            StepNode("v2", "Verifier", "check", "Verify docs", 80.0, 2),
            StepNode("v3", "Analyst", "compute", "Run python calc", 180.0, 3),
            StepNode("v4", "Synthesizer", "answer", "Final answer", 120.0, 4),
        ]
        edges = [("v0", "v1"), ("v1", "v2"), ("v0", "v3"), ("v0", "v4")]
        return Trajectory(
            trajectory_id="t_sample",
            query="Compute revenue growth.",
            nodes=nodes,
            edges=edges,
            is_success=True,
        )

    def test_structural_unrolling_handles_dag_and_cycles(self) -> None:
        nodes = [
            StepNode("n0", "A", "start", "init", 50.0, 0),
            StepNode("n1", "B", "step1", "branch 1", 60.0, 1),
            StepNode("n2", "C", "step2", "branch 2", 70.0, 2),
            StepNode("n3", "D", "join", "diamond join + cycle", 80.0, 3),
        ]
        # Diamond n1->n3, n2->n3 plus feedback cycle n3->n1
        edges = [("n0", "n1"), ("n0", "n2"), ("n1", "n3"), ("n2", "n3"), ("n3", "n1")]
        non_tree = Trajectory("dag_1", "test query", nodes=nodes, edges=edges)
        self.assertFalse(non_tree.is_valid_tree())

        unrolled = structural_unroll(non_tree, max_cycle_repeats=1)
        self.assertTrue(unrolled.is_valid_tree())
        orig_ids = {n.orig_node_id for n in unrolled.nodes}
        self.assertEqual(orig_ids, {"n0", "n1", "n2", "n3"})
        # Shared node n3 should be duplicated across branches
        self.assertGreater(unrolled.num_nodes, non_tree.num_nodes)

    def test_data_augmentation_dedup_and_root_to_node_paths(self) -> None:
        t1 = self._sample_tree()
        t1_clone = self._sample_tree()
        t1_clone.trajectory_id = "t_clone"

        consolidated = consolidate_near_duplicates(
            [t1, t1_clone],
            embed_fn=self.extractor.embed_texts,
            struct_threshold=0.90,
            content_threshold=0.92,
        )
        self.assertEqual(len(consolidated), 1)

        paths = extract_root_to_node_paths(t1, include_single_root=False)
        # 5 nodes total, root excluded -> 4 distinct root-to-node paths (to v1, v2, v3, v4)
        self.assertEqual(len(paths), 4)
        path_to_v2 = [p for p in paths if p.trajectory_id.endswith("v2")][0]
        self.assertTrue(path_to_v2.is_valid_tree())
        self.assertEqual([n.node_id for n in path_to_v2.nodes], ["v0", "v1", "v2"])

    def test_dual_view_features_eq1_and_root_zero_history(self) -> None:
        t = self._sample_tree()
        feat = self.extractor.extract(t)
        self.assertEqual(feat.h_agent.shape, (5, 384))
        self.assertEqual(feat.q_task.shape, (5, 384))
        self.assertEqual(feat.r_history.shape, (5, 384))

        # Root (index 0) must have r_0 = 0 and is_root = 1.0 (Section 4.2 line 283)
        self.assertEqual(float(feat.is_root[0]), 1.0)
        self.assertTrue(np.allclose(feat.r_history[0], 0.0))

        # Node v2 (index 2) has ancestors [v0, v1]; verify r_2 == mean(rho(x_0, x_2), rho(x_1, x_2))
        expected_pairs = self.extractor.embed_pairs(
            [(t.nodes[0].content, t.nodes[2].content), (t.nodes[1].content, t.nodes[2].content)]
        )
        expected_r2 = np.mean(expected_pairs, axis=0)
        self.assertTrue(np.allclose(feat.r_history[2], expected_r2, atol=1e-6))

        # Partial semantic masking preserves topology
        masked = apply_partial_semantic_mask(feat, mask_prob=0.5, seed=7)
        self.assertTrue(np.array_equal(masked.adjacency, feat.adjacency))

    def test_vectorized_tree_lstm_matches_recursive_reference(self) -> None:
        t1 = self._sample_tree()
        bench = generate_synthetic_benchmark(num_seed_normals=3, num_replays=0, num_handcraft_failures=0, num_automated_failures=0)
        trees = [t1] + bench["seed_normals"]
        feats = self.extractor.extract_batch(trees)

        encoder = ChildSumTreeLSTMEncoder(input_dim=128, hidden_dim=128, use_structure_view=True)
        encoder.eval()

        total_n = sum(f.num_nodes for f in feats)
        e_flat = torch.randn(total_n, 128)
        batch_children = [f.children for f in feats]
        batch_heights = [f.heights for f in feats]

        g_vec = encoder(e_flat, batch_children, batch_heights)

        offset = 0
        for f in feats:
            n = f.num_nodes
            g_rec, _ = encoder.forward_single_recursive(e_flat[offset : offset + n], f.children)
            max_diff = torch.max(torch.abs(g_vec[offset : offset + n] - g_rec)).item()
            self.assertLess(max_diff, 1e-5)
            offset += n

    def test_all_five_table3_encoders_and_root_history_loss_exclusion(self) -> None:
        t = self._sample_tree()
        feat = self.extractor.extract(t)
        scaler = TokenCountScaler().fit([feat])
        collated = collate_trajectory_features([feat], scaler, torch.device("cpu"))

        for enc_name in ("tree_lstm", "mlp", "transformer", "tree_transformer", "gat"):
            mcfg = ModelConfig(encoder_type=enc_name)
            vae = DuoTraceVAE(mcfg)
            out = vae(
                h_agent=collated.h_agent,
                h_operator=collated.h_operator,
                s_content=collated.s_content,
                q_task=collated.q_task,
                r_history=collated.r_history,
                y_token=collated.y_token,
                is_root=collated.is_root,
                batch_children=collated.batch_children,
                batch_heights=collated.batch_heights,
                loss_cfg=TrainingConfig(),
                sample_latent=True,
            )
            self.assertEqual(out.mu_z.shape, (5, 64))
            out.total_loss.backward()

        # Verify exact trainable parameter count matches Appendix E (757,890 parameters)
        vae = DuoTraceVAE(ModelConfig(encoder_type="tree_lstm"))
        total_trainable_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
        self.assertEqual(total_trainable_params, 757890)

        # Verify root's history-relation target does NOT affect root reconstruction error (Eq. 4)
        vae.eval()
        out_a = vae(
            h_agent=collated.h_agent,
            h_operator=collated.h_operator,
            s_content=collated.s_content,
            q_task=collated.q_task,
            r_history=collated.r_history,
            y_token=collated.y_token,
            is_root=collated.is_root,
            batch_children=collated.batch_children,
            batch_heights=collated.batch_heights,
            sample_latent=False,
        )
        # Perturb target r_history ONLY at root (index 0), keeping e_i identical via hook/check:
        # Specifically check that node_rec_error[0] equals sum of only 4 blocks (agent, op, content, query)
        red = TrainingConfig().feature_loss_reduction
        expected_root_rec = (
            vae._feature_error(collated.h_agent[0:1], out_a.recon_agent[0:1], red)
            + vae._feature_error(collated.h_operator[0:1], out_a.recon_operator[0:1], red)
            + vae._feature_error(collated.s_content[0:1], out_a.recon_content[0:1], red)
            + vae._feature_error(collated.q_task[0:1], out_a.recon_query[0:1], red)
        ).item()
        self.assertAlmostEqual(out_a.node_rec_error[0].item(), expected_root_rec, places=5)

    def test_anomaly_scoring_equations_and_context_filtering(self) -> None:
        t = self._sample_tree()
        feat = self.extractor.extract(t)
        scaler = TokenCountScaler().fit([feat])
        vae = DuoTraceVAE(ModelConfig())
        scorer = AnomalyScorer(vae, scaler)
        res = scorer.score(feat)

        # Eq. (6): Z-scores have mean ~ 0 and population std ~ 1
        self.assertAlmostEqual(float(np.mean(res.norm_scores_z)), 0.0, places=5)
        self.assertAlmostEqual(float(np.std(res.norm_scores_z, ddof=0)), 1.0, places=4)

        # Eq. (7): Root Delta Z == 0; child v2 (idx 2, parent idx 1) Delta Z == Z[2] - Z[1]
        self.assertAlmostEqual(float(res.delta_z[0]), 0.0, places=6)
        self.assertAlmostEqual(
            float(res.delta_z[2]),
            float(res.norm_scores_z[2] - res.norm_scores_z[1]),
            places=5,
        )

        # Eq. (8): R(v_i) == Z(v_i) + alpha * max(0, Delta Z(v_i))
        alpha = scorer.attribution_cfg.alpha_mutation
        expected_r2 = res.norm_scores_z[2] + alpha * max(0.0, res.delta_z[2])
        self.assertAlmostEqual(float(res.ranking_scores_r[2]), float(expected_r2), places=5)

        # Top 20% of 5 nodes -> K = ceil(1.0) = 1 candidate; context expands parent + direct children
        self.assertEqual(compute_budget_k(5, 0.20), 1)
        ev = DuoTraceFilter().filter(t, res)
        self.assertEqual(len(ev.candidate_node_ids), 1)
        # Execution order preserved
        orders = [n.exec_order for n in ev.retained_nodes]
        self.assertEqual(orders, sorted(orders))

    def test_end_to_end_training_and_root_cause_recall_and_ndcg(self) -> None:
        cfg = DuoTraceConfig()
        cfg.semantic.backend = "hash"
        cfg.training.epochs = 25
        bench = generate_synthetic_benchmark(
            num_seed_normals=10,
            num_replays=12,
            num_handcraft_failures=8,
            num_automated_failures=12,
            seed=123,
        )
        aug = build_augmented_training_set(
            bench["seed_normals"],
            bench["replays"],
            config=cfg.augmentation,
            embed_fn=self.extractor.embed_texts,
        )
        train_feats = self.extractor.extract_batch(aug)
        trainer = DuoTraceTrainer(cfg)
        history = trainer.fit(train_feats, verbose=False)
        self.assertLess(history[-1]["total"], history[0]["total"])

        scorer = AnomalyScorer(
            trainer.model,
            trainer.token_scaler,
            attribution_cfg=cfg.attribution,
            loss_cfg=cfg.training,
            device=trainer.device,
        )
        fail_feats = self.extractor.extract_batch(bench["failures"])
        scores = scorer.score_batch(fail_feats)
        r20 = compute_recall_at_ratio(bench["failures"], scores, ratio=0.20)
        self.assertGreaterEqual(r20, 85.0)

        ndcg = compute_ndcg_at_k(["v3", "v1", "v0"], {"v3": 2.0, "v1": 1.0}, k=5)
        self.assertAlmostEqual(ndcg, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
