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
| **Sec. 4.1 (LLM Data Gen)** | **LLM Trajectory Generator** (Native SWE-bench / VitaBench / WebArena prompts + post-generation Outcome Verification via Ark API) | `duotrace/data/llm_prompts.py`, `duotrace/data/llm_generator.py`, `scripts/generate_llm_benchmark_data.py` |

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt

# (Optional) Install pretrained HuggingFace encoders for real text benchmarks:
pip install sentence-transformers transformers
```

### 2. Generate Native Benchmark Trajectories via LLM API (SWE-bench / VitaBench / WebArena)

`duotrace/data/llm_prompts.py` provides native-schema prompts for **SWE-bench**, **VitaBench**, and **WebArena** together with a **post-generation Outcome Verification** prompt (Section 4.1). Set `ARK_API_KEY` and run:

```bash
export ARK_API_KEY="your-ark-api-key"

python scripts/generate_llm_benchmark_data.py \
  --output-dir data/llm_native_benchmarks \
  --normal-count 700 \
  --failure-count 250 \
  --min-steps 20 \
  --max-steps 34 \
  --workers 8
```

This exports both native JSON trajectories (`raw_native_benchmark_format/`) and DUOTRACE invocation-tree JSONL files (`duotrace_jsonl/normal_train_all.jsonl` & `failure_test_all.jsonl`) with automatic checkpoint/resume.

### 3. Download, Train & Evaluate on Who&When (Pre-`mistake_step` Normal Prefixes)

```bash
# Download official 184 Who&When instances (58 Hand-Crafted + 126 Algorithm-Generated):
python scripts/download_who_and_when.py

# Truncate normal prefixes before mistake_step, train DUOTRACE, and evaluate:
python scripts/run_who_and_when.py --semantic-backend huggingface

# Fast run (skipping 9-variant ablation sweep) or offline hash embeddings:
python scripts/run_who_and_when.py --semantic-backend huggingface --skip-ablations
python scripts/run_who_and_when.py --semantic-backend hash
```

### 4. Run End-to-End Synthetic Demo & Unit Tests

```bash
python -m unittest discover -s tests -v
python scripts/demo_pipeline.py
```

### 5. Train on Custom Normal Trajectories (JSONL)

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

```bash
python scripts/train.py \
  --config configs/default.yaml \
  --train-jsonl data/llm_native_benchmarks/duotrace_jsonl/normal_train_all.jsonl \
  --semantic-backend huggingface \
  --output-ckpt checkpoints/duotrace_vae.pt
```

### 6. Online Failure Attribution with Real LLMs (Qwen3.5-plus / GPT-5 / DeepSeek-R1)

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"

python scripts/attribute.py \
  --ckpt checkpoints/duotrace_vae.pt \
  --eval-jsonl data/llm_native_benchmarks/duotrace_jsonl/failure_test_all.jsonl \
  --filter duotrace \
  --judge correct \
  --llm-model qwen3.5-plus \
  --output-jsonl outputs/predictions.jsonl
```
