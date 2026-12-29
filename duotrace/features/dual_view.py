"""Dual-View Semantic & Structural Feature Extraction (Section 4.2 & Appendix B).

Implements:
- Single-text embeddings via Sentence Transformer phi (default: all-MiniLM-L6-v2, 384-d):
    h_{a_i} = phi(a_i),  h_{o_i} = phi(o_i),  s_i = phi(x_i)
- Text-pair relation embeddings via pretrained pair encoder rho (Eq. 1):
    q_i = rho(Q, x_i)
    r_i = (1 / |A_i|) * sum_{v_j in A_i} rho(x_j, x_i)   for |A_i| > 0,  and r_root = 0
- Structural View adjacency matrix A (A_ij = 1 iff v_i directly invokes v_j)
- Partial semantic observability masking (20% random field masking, Section 5.6 Table 4)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import random
from typing import Protocol
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from duotrace.config import SemanticConfig
from duotrace.data.trajectory import Trajectory


@dataclass
class TrajectoryFeatures:
    """Extracted dual-view features for a single rooted tree trajectory T = (V, E)."""

    trajectory_id: str
    num_nodes: int
    h_agent: np.ndarray       # (N, d_phi)
    h_operator: np.ndarray    # (N, d_phi)
    s_content: np.ndarray     # (N, d_phi)
    q_task: np.ndarray        # (N, d_rho)
    r_history: np.ndarray     # (N, d_rho), 0 vector for root
    token_counts: np.ndarray  # (N,) raw y_{t_i}
    is_root: np.ndarray       # (N,) float32: 1.0 for root, 0.0 for non-root
    adjacency: np.ndarray     # (N, N) float32 invocation adjacency matrix A
    parents: list[int]        # len N, -1 for root
    children: list[list[int]] # len N
    heights: list[int]        # len N, bottom-up subtree height (0 for leaves)
    node_ids: list[str]
    orig_node_ids: list[str]
    candidate_mask: list[bool] | None = None  # True if node is an eligible agent step

    def clone(self) -> "TrajectoryFeatures":
        return TrajectoryFeatures(
            trajectory_id=self.trajectory_id,
            num_nodes=self.num_nodes,
            h_agent=self.h_agent.copy(),
            h_operator=self.h_operator.copy(),
            s_content=self.s_content.copy(),
            q_task=self.q_task.copy(),
            r_history=self.r_history.copy(),
            token_counts=self.token_counts.copy(),
            is_root=self.is_root.copy(),
            adjacency=self.adjacency.copy(),
            parents=list(self.parents),
            children=[list(c) for c in self.children],
            heights=list(self.heights),
            node_ids=list(self.node_ids),
            orig_node_ids=list(self.orig_node_ids),
            candidate_mask=list(self.candidate_mask) if self.candidate_mask is not None else None,
        )


class SemanticEncoderBackend(Protocol):
    """Protocol for single-text encoder phi and text-pair encoder rho."""

    phi_dim: int
    rho_dim: int

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def encode_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        ...


class HashSemanticBackend:
    """Offline deterministic 384-d semantic & pair-relation backend using signed n-gram projections.

    Enables instant offline execution, testing, and demo runs without downloading HuggingFace
    checkpoints while preserving multi-dimensional semantic and relational geometry.
    """

    def __init__(
        self,
        phi_dim: int = 384,
        rho_dim: int = 384,
        normalize: bool = True,
        seed: int = 17,
    ) -> None:
        self.phi_dim = phi_dim
        self.rho_dim = rho_dim
        self.normalize = normalize
        rng = np.random.RandomState(seed)
        # Fixed projection matrix mapping [u, v, u*v, |u-v|] -> rho_dim for pair relation rho(a, b)
        self._pair_proj = (
            rng.randn(4 * phi_dim, rho_dim).astype(np.float32) / np.sqrt(4 * phi_dim)
        )

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.phi_dim, dtype=np.float32)
        cleaned = (text or "").strip().lower()
        if not cleaned:
            return vec

        words = cleaned.split()
        features: list[str] = []
        # Word unigrams and bigrams
        for idx, w in enumerate(words):
            features.append(f"w1:{w}")
            if idx + 1 < len(words):
                features.append(f"w2:{w}_{words[idx + 1]}")
        # Character 4-grams (capped for efficiency)
        compact = cleaned[:256]
        for i in range(max(0, len(compact) - 3)):
            features.append(f"c4:{compact[i:i + 4]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % self.phi_dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[bucket] += sign

        if self.normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec /= norm
        return vec

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.phi_dim), dtype=np.float32)
        return np.stack([self._embed_one(t) for t in texts], axis=0)

    def encode_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, self.rho_dim), dtype=np.float32)
        left_embs = self.encode_texts([p[0] for p in pairs])
        right_embs = self.encode_texts([p[1] for p in pairs])
        joint = np.concatenate(
            [left_embs, right_embs, left_embs * right_embs, np.abs(left_embs - right_embs)],
            axis=-1,
        )
        rel = joint @ self._pair_proj
        if self.normalize:
            norms = np.linalg.norm(rel, axis=-1, keepdims=True)
            rel = np.where(norms > 1e-8, rel / np.maximum(norms, 1e-8), rel)
        return rel.astype(np.float32)


class HuggingFaceSemanticBackend:
    """Pretrained Sentence Transformer phi and Text-Pair Transformer rho (Section 4.2 & Appendix B).

    - phi: `sentence-transformers/all-MiniLM-L6-v2` (384-d)
    - rho: `cross-encoder/ms-marco-MiniLM-L-6-v2` backbone `AutoModel` extracting 384-d pooled
      hidden representations over joint `[CLS] text_a [SEP] text_b [SEP]` inputs.
    """

    def __init__(self, config: SemanticConfig) -> None:
        import time
        import torch
        from transformers import AutoModel, AutoTokenizer

        def _load_with_retry(loader_fn, repo_id: str, retries: int = 5):
            last_err = None
            for attempt in range(retries):
                try:
                    return loader_fn(repo_id)
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            raise last_err  # type: ignore[misc]

        self.config = config
        self._torch = torch
        if config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device

        # Load phi (Sentence Transformer)
        self._st_model = None
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(config.phi_model_name, device=self.device)
            self.phi_dim = int(self._st_model.get_sentence_embedding_dimension())
        except ImportError:
            self._phi_tokenizer = _load_with_retry(AutoTokenizer.from_pretrained, config.phi_model_name)
            self._phi_model = _load_with_retry(AutoModel.from_pretrained, config.phi_model_name).to(self.device)
            self._phi_model.eval()
            self.phi_dim = int(self._phi_model.config.hidden_size)

        # Load rho (Pretrained text-pair encoder backbone hidden representation)
        self._rho_tokenizer = _load_with_retry(AutoTokenizer.from_pretrained, config.rho_model_name)
        self._rho_model = _load_with_retry(AutoModel.from_pretrained, config.rho_model_name).to(self.device)
        self._rho_model.eval()
        self.rho_dim = int(self._rho_model.config.hidden_size)

    def _mean_pool(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = self._torch.sum(last_hidden_state * mask, dim=1)
        counts = self._torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.phi_dim), dtype=np.float32)
        if self._st_model is not None:
            embs = self._st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=self.config.normalize_embeddings,
            )
            return embs.astype(np.float32)

        torch = self._torch
        # Sort by character length to minimize padding waste on CPU, then restore original order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(sorted_texts), batch_size):
                chunk = sorted_texts[start : start + batch_size]
                encoded = self._phi_tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt",
                ).to(self.device)
                model_out = self._phi_model(**encoded)
                pooled = self._mean_pool(model_out.last_hidden_state, encoded["attention_mask"])
                if self.config.normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                outputs.append(pooled.cpu().numpy().astype(np.float32))
        sorted_arr = np.concatenate(outputs, axis=0)
        unsorted = np.empty_like(sorted_arr)
        for sorted_pos, orig_idx in enumerate(order):
            unsorted[orig_idx] = sorted_arr[sorted_pos]
        return unsorted

    def encode_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
        if not pairs:
            return np.zeros((0, self.rho_dim), dtype=np.float32)
        torch = self._torch
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        sorted_pairs = [pairs[i] for i in order]
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(sorted_pairs), batch_size):
                chunk = sorted_pairs[start : start + batch_size]
                texts_a = [p[0] for p in chunk]
                texts_b = [p[1] for p in chunk]
                encoded = self._rho_tokenizer(
                    texts_a,
                    texts_b,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt",
                ).to(self.device)
                model_out = self._rho_model(**encoded)
                pooled = self._mean_pool(model_out.last_hidden_state, encoded["attention_mask"])
                if self.config.normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                outputs.append(pooled.cpu().numpy().astype(np.float32))
        sorted_arr = np.concatenate(outputs, axis=0)
        unsorted = np.empty_like(sorted_arr)
        for sorted_pos, orig_idx in enumerate(order):
            unsorted[orig_idx] = sorted_arr[sorted_pos]
        return unsorted


class DualViewFeatureExtractor:
    """Constructs Semantic View (Eq. 1) and Structural View (adjacency A) features with caching."""

    def __init__(
        self,
        config: SemanticConfig | None = None,
        backend: SemanticEncoderBackend | None = None,
    ) -> None:
        self.config = config or SemanticConfig()
        if backend is not None:
            self.backend = backend
        elif self.config.backend == "hash":
            self.backend = HashSemanticBackend(
                phi_dim=self.config.phi_dim,
                rho_dim=self.config.rho_dim,
                normalize=self.config.normalize_embeddings,
            )
        elif self.config.backend == "huggingface":
            self.backend = HuggingFaceSemanticBackend(self.config)
        else:
            # "auto": prefer HuggingFace if transformers is installed, else fallback to HashSemanticBackend
            try:
                import transformers  # noqa: F401

                self.backend = HuggingFaceSemanticBackend(self.config)
            except Exception:
                self.backend = HashSemanticBackend(
                    phi_dim=self.config.phi_dim,
                    rho_dim=self.config.rho_dim,
                    normalize=self.config.normalize_embeddings,
                )

        self._text_cache: dict[str, np.ndarray] = {}
        self._pair_cache: dict[tuple[str, str], np.ndarray] = {}

    @property
    def phi_dim(self) -> int:
        return self.backend.phi_dim

    @property
    def rho_dim(self) -> int:
        return self.backend.rho_dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        missing = list({t for t in texts if t not in self._text_cache})
        if missing:
            encoded = self.backend.encode_texts(missing)
            for t, vec in zip(missing, encoded):
                self._text_cache[t] = vec
        return np.stack([self._text_cache[t] for t in texts], axis=0)

    def embed_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, self.rho_dim), dtype=np.float32)
        missing = list({p for p in pairs if p not in self._pair_cache})
        if missing:
            encoded = self.backend.encode_pairs(missing)
            for p, vec in zip(missing, encoded):
                self._pair_cache[p] = vec
        return np.stack([self._pair_cache[p] for p in pairs], axis=0)

    def extract_batch(self, trajectories: list[Trajectory]) -> list[TrajectoryFeatures]:
        """Batch-extract dual-view features for a list of trajectories (deduplicating encoder calls)."""
        trees = [t.ensure_tree() for t in trajectories]

        # Pre-warm caches across the whole batch in two bulk calls
        all_single_texts: set[str] = set()
        all_pairs: set[tuple[str, str]] = set()
        tree_ancestors: list[list[list[int]]] = []

        for tree in trees:
            anc_list = tree.ancestor_indices()
            tree_ancestors.append(anc_list)
            for i, node in enumerate(tree.nodes):
                all_single_texts.add(node.agent)
                all_single_texts.add(node.operator)
                all_single_texts.add(node.content)
                all_pairs.add((tree.query, node.content))
                for anc_idx in anc_list[i]:
                    all_pairs.add((tree.nodes[anc_idx].content, node.content))

        if all_single_texts:
            self.embed_texts(list(all_single_texts))
        if all_pairs:
            self.embed_pairs(list(all_pairs))

        results: list[TrajectoryFeatures] = []
        for tree, anc_list in zip(trees, tree_ancestors):
            results.append(self._assemble_single(tree, anc_list))
        return results

    def extract(self, trajectory: Trajectory) -> TrajectoryFeatures:
        return self.extract_batch([trajectory])[0]

    def _assemble_single(
        self,
        tree: Trajectory,
        anc_list: list[list[int]],
    ) -> TrajectoryFeatures:
        n = tree.num_nodes
        h_agent = self.embed_texts([node.agent for node in tree.nodes])
        h_operator = self.embed_texts([node.operator for node in tree.nodes])
        s_content = self.embed_texts([node.content for node in tree.nodes])
        q_task = self.embed_pairs([(tree.query, node.content) for node in tree.nodes])

        # Eq. (1): r_i = (1 / |A_i|) * sum_{v_j in A_i} rho(x_j, x_i) if |A_i| > 0 else 0
        r_history = np.zeros((n, self.rho_dim), dtype=np.float32)
        parents = tree.parent_indices()
        is_root = np.zeros((n,), dtype=np.float32)

        for i, node in enumerate(tree.nodes):
            ancs = anc_list[i]
            if not ancs or parents[i] == -1:
                is_root[i] = 1.0
                # Root history relation explicitly set to 0 (Section 4.2 line 283)
                r_history[i] = 0.0
            else:
                pair_embs = self.embed_pairs([(tree.nodes[j].content, node.content) for j in ancs])
                r_history[i] = np.mean(pair_embs, axis=0).astype(np.float32)

        token_counts = np.array(
            [float(node.token_count or 1.0) for node in tree.nodes],
            dtype=np.float32,
        )
        adjacency = np.array(tree.adjacency_matrix(), dtype=np.float32)

        candidate_mask = [
            (node.orig_node_id != "__virtual_root__")
            and not bool(node.metadata.get("is_human_prompt", False))
            for node in tree.nodes
        ]

        return TrajectoryFeatures(
            trajectory_id=tree.trajectory_id,
            num_nodes=n,
            h_agent=h_agent,
            h_operator=h_operator,
            s_content=s_content,
            q_task=q_task,
            r_history=r_history,
            token_counts=token_counts,
            is_root=is_root,
            adjacency=adjacency,
            parents=parents,
            children=tree.children_indices(),
            heights=tree.node_heights(),
            node_ids=[node.node_id for node in tree.nodes],
            orig_node_ids=[node.orig_node_id or node.node_id for node in tree.nodes],
            candidate_mask=candidate_mask,
        )


def apply_partial_semantic_mask(
    features: TrajectoryFeatures,
    mask_prob: float = 0.20,
    seed: int | None = None,
) -> TrajectoryFeatures:
    """Randomly mask semantic fields with probability `mask_prob` while preserving topology.

    Implements the Partial Semantic Observability evaluation protocol from Section 5.6 (Table 4).
    """
    rng = random.Random(seed)
    masked = features.clone()
    for i in range(masked.num_nodes):
        if rng.random() < mask_prob:
            masked.h_agent[i] = 0.0
        if rng.random() < mask_prob:
            masked.h_operator[i] = 0.0
        if rng.random() < mask_prob:
            masked.s_content[i] = 0.0
            masked.q_task[i] = 0.0
            masked.r_history[i] = 0.0
    return masked
