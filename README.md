# LLM Trajectory Generator (SWE-bench / VitaBench / WebArena Native Schemas)

Standalone LLM trajectory generation code using the ByteDance Ark `/api/v3/responses` API with:
- **Native SWE-bench Prompt** (`NATIVE_SWEBENCH_SYSTEM_PROMPT`): ReAct software engineering loop (`bash`, `open_file`, `search_repo`, `edit_file`, `run_pytest`, `git_diff`, `submit`).
- **Native VitaBench Prompt** (`NATIVE_VITABENCH_SYSTEM_PROMPT`): Multi-turn interactive tool-calling service schema (`user` / `assistant` / `tool` JSON observations).
- **Native WebArena Prompt** (`NATIVE_WEBARENA_SYSTEM_PROMPT`): BrowserGym / Accessibility-Tree observation $\to$ thought $\to$ atomic browser action schema.
- **Post-Generation Outcome Verification Prompt** (`OUTCOME_VERIFIER_PROMPT`): Verifies normal trajectories against `reference_answer` strictly after generation (no answer leakage to the generator).

## Files

- `llm_prompts.py`: Native prompts for SWE-bench, VitaBench, WebArena, task expansion, and post-generation Outcome Verification.
- `llm_generator.py`: `ArkResponsesClient`, concurrent batch generation with checkpoint/resume, and JSON/JSONL export.
- `generate_llm_benchmark_data.py`: CLI entrypoint.

## Quick Start

```bash
pip install -r requirements.txt

export ARK_API_KEY="your-ark-api-key"

python generate_llm_benchmark_data.py \
  --output-dir data/llm_native_benchmarks \
  --normal-count 700 \
  --failure-count 250 \
  --min-steps 20 \
  --max-steps 34 \
  --workers 8
```

PowerShell:

```powershell
$env:ARK_API_KEY = "your-ark-api-key"
python generate_llm_benchmark_data.py `
  --output-dir data/llm_native_benchmarks `
  --normal-count 700 `
  --failure-count 250 `
  --min-steps 20 `
  --max-steps 34 `
  --workers 8
```
