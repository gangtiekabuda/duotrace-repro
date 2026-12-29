r"""CLI script to generate native SWE-bench, VitaBench, and WebArena trajectories
with post-generation Outcome Verification via the ByteDance Ark Responses API.

Usage (PowerShell):
  $env:ARK_API_KEY = "your-ark-api-key"
  .\.venv\Scripts\python.exe scripts/generate_llm_benchmark_data.py `
      --normal-count 700 --failure-count 250 --min-steps 20 --max-steps 34 --workers 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.data.llm_generator import (
    ArkResponsesClient,
    DEFAULT_ARK_MODEL,
    DEFAULT_ARK_URL,
    run_batch_llm_generation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate native SWE-bench/VitaBench/WebArena trajectories via Ark LLM API."
    )
    parser.add_argument("--api-key", type=str, default=None, help="Ark API key (defaults to $ARK_API_KEY).")
    parser.add_argument("--model", type=str, default=DEFAULT_ARK_MODEL)
    parser.add_argument("--endpoint-url", type=str, default=DEFAULT_ARK_URL)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning tokens.")
    parser.add_argument("--enable-web-search", action="store_true", help="Enable Ark web_search tool.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "llm_native_benchmarks"),
    )
    parser.add_argument("--normal-count", type=int, default=700, help="Number of normal trajectories.")
    parser.add_argument("--failure-count", type=int, default=250, help="Number of cascading failure trajectories.")
    parser.add_argument("--min-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=34)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent API worker threads.")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-generation Outcome Verification.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = ArkResponsesClient(
        api_key=args.api_key,
        model=args.model,
        endpoint_url=args.endpoint_url,
        enable_thinking=args.enable_thinking,
        enable_web_search=args.enable_web_search,
    )
    manifest = run_batch_llm_generation(
        client=client,
        output_dir=args.output_dir,
        normal_count=args.normal_count,
        failure_count=args.failure_count,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        workers=args.workers,
        verify_outcome=not args.no_verify,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
