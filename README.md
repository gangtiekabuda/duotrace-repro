# DUOTRACE: Cascade Failure Attribution for Multi-Agent Systems

Faithful PyTorch reproduction of **DUOTRACE** (*"Cascade Failure Attribution for Multi-Agent Systems"*), a plug-and-play **detect-before-attribute** framework for LLM-based multi-agent failure attribution.

## Method Overview & Code Mapping

| Paper Section | Method Component | Implementation File |
| :--- | :--- | :--- |
| **Sec. 3.1 & 5.6** | Rooted execution tree $\mathcal{T}=(\mathcal{V},\mathcal{E})$ & non-tree **Structural Unrolling** | `duotrace/data/trajectory.py` |
| **Sec. 4.1** | **Outcome-Verified Replay**, near-duplicate consolidation & **Root-to-Node Path Extraction** | `duotrace/data/augmentation.py` |
| **Sec. 4.2 (Eq. 1)** | **Dual-View Features**: Sentence Transformer $\phi$ (`all-MiniLM-L6-v2`, 384-d) for $\mathbf{h}_{a_i}, \mathbf{h}_{o_i}, \mathbf{s}_i$, text-pair encoder $\rho$ for $\mathbf{q}_i, \mathbf{r}_i$ ($\mathbf{r}_{\text{root}}=\mathbf{0}$), and invocation matrix $\mathbf{A}$ | `duotrace/features/dual_view.py` |
| **Sec. 4.2 (Eq. 2)** | **Semantic Fusion**: affine projections $P_s, P_q, P_r \to \mathbf{h}_i^{\text{sem}} \to 128\text{-d } \mathbf{e}_i$ | `duotrace/models/fusion.py` |
| **Sec. 4.3 (Eq. 3) & Sec. 5.5** | **Child-Sum Tree-LSTM** (128-d hidden states, height-batched vectorization) + Table 3 baselines (`MLP`, `Transformer`, `Tree-Transformer`, `GAT`) | `duotrace/models/encoders.py` |
| **Sec. 4.3 (Eq. 4–5) & App. C, E** | **Multi-Objective Tree-LSTM VAE** (**757,890** trainable params): 64-d Gaussian posterior, 5 separate ReLU MLP heads (`64->128->384`, excluding $\mathbf{r}_{\text{root}}$) + token Gaussian NLL head (`64->128->2`, $\lambda_t=0.94$, $\beta=0.01$, Adam `lr=2e-3`, `batch_size=32`, 50 epochs) | `duotrace/models/vae.py`, `duotrace/training/trainer.py` |
| **Sec. 4.4 (Eq. 6–8) & App. C** | **Online Anomaly Scoring**: posterior-mean decoding $S(v_i)$, trajectory Z-norm $Z(v_i)$, parent-relative mutation $\Delta Z(v_i)$, ranking $R(v_i)$ ($\alpha=0.41$) | `duotrace/attribution/scorer.py` |
| **Sec. 4.4 & 5.3** | **Context-Preserving Candidate Filtering**: top $K=\lceil 0.2N \rceil$ nodes + direct parent & children deduplicated in execution order (+ Random / Rule / Top-K baselines) | `duotrace/attribution/filter.py` |
| **Sec. 5.1–5.7** | **Downstream LLM Judges** (`DirectPromptJudge`, `ECHOJudge`, `CORRECTJudge`) & Metrics (`Agent Acc`, `Step Acc`, `R@20%`, `nDCG@5`) | `duotrace/attribution/judges.py`, `duotrace/evaluation/metrics.py` |
| **Sec. 5.1 (Who&When)** | **Who&When Benchmark Loader** (58 Hand-Crafted + 126 Automated), hierarchical invocation tree builder, & pre-`mistake_step` normal prefix truncator | `duotrace/data/who_and_when.py`, `scripts/download_who_and_when.py`, `scripts/run_who_and_when.py` |
| **Sec. 4.1 & 5.1** | **Who&When-Style Trajectory Synthesizer** (locally generates Magnetic-One & CaptainAgent normal training trajectories + annotated cascading failure test trajectories) | `duotrace/data/who_and_when_synthesizer.py`, `scripts/generate_who_and_when_data.py` |

## Quick Start

### 1. Environment Setup

```powershell
# Using the pre-configured virtual environment in this workspace:
.\.venv\Scripts\Activate.ps1

# (Optional) Install pretrained HuggingFace encoders for real text benchmarks:
pip install sentence-transformers transformers
```

### 2. Train & Evaluate on Who&When (Pre-`mistake_step` Normal Prefixes)

All 184 Who&When JSON instances (`data/who_and_when/Hand-Crafted` & `data/who_and_when/Algorithm-Generated`) are already downloaded locally. To truncate normal prefixes before `mistake_step`, train DUOTRACE, and evaluate on Who&When:

```powershell
# With pretrained HuggingFace MiniLM encoders (GPU recommended, or CPU):
.\.venv\Scripts\python.exe scripts/run_who_and_when.py --semantic-backend huggingface

# Fast run (skipping 9-variant ablation sweep):
.\.venv\Scripts\python.exe scripts/run_who_and_when.py --semantic-backend huggingface --skip-ablations

# Instant offline run with deterministic 384-d hash embeddings:
.\.venv\Scripts\python.exe scripts/run_who_and_when.py --semantic-backend hash
```

### 3. Run End-to-End Synthetic Demo & Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/demo_pipeline.py
```

### 4. Train on Custom Normal Trajectories (JSONL)

Each line in `--train-jsonl` represents a trajectory:

```json
{
  "trajectory_id": "run_001",
  "query": "Find CloudAI's Q3 2025 revenue growth rate.",
  "is_success": true,
  "nodes": [
    {"node_id": "v0", "agent": "Orchestrator", "operator": "plan", "content": "...", "token_count": 95, "exec_order": 0},
    {"node_id": "v1", "agent": "Retriever", "operator": "search", "content": "...", "token_count": 180, "exec_order": 1}
  ],
  "edges": [["v0", "v1"]]
}
```

Train the detector:

```powershell
.\.venv\Scripts\python.exe scripts/train.py `
  --config configs/default.yaml `
  --train-jsonl path/to/normal_trajectories.jsonl `
  --replay-jsonl path/to/verified_replays.jsonl `
  --semantic-backend huggingface `
  --output-ckpt checkpoints/duotrace_vae.pt
```

### 4. Online Failure Attribution with Real LLMs (Qwen3.5-plus / GPT-5 / DeepSeek-R1)

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

.\.venv\Scripts\python.exe scripts/attribute.py `
  --ckpt checkpoints/duotrace_vae.pt `
  --eval-jsonl path/to/failed_trajectories.jsonl `
  --filter duotrace `
  --judge correct `
  --llm-model qwen3.5-plus `
  --output-jsonl outputs/predictions.jsonl
```
