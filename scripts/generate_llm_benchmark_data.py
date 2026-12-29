r"""CLI script to generate 900+ LLM-simulated Who&When-style trajectories from
SWE-bench, VitaBench, and WebArena tasks via the ByteDance Ark Responses API.

Usage (PowerShell):
  $env:ARK_API_KEY = "your-ark-api-key"
  .\.venv\Scripts\python.exe scripts/generate_llm_benchmark_data.py `
      --hc-normal 300 --ag-normal 400 --hc-failure 100 --ag-failure 150 `
      --min-hc-steps 50 --min-ag-steps 20 --workers 8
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
        description="Generate 900+ Who&When-style trajectories from SWE-bench/VitaBench/WebArena via Ark LLM API."
    )
    parser.add_argument("--api-key", type=str, default=None, help="Ark API key (defaults to $ARK_API_KEY).")
    parser.add_argument("--model", type=str, default=DEFAULT_ARK_MODEL)
    parser.add_argument("--endpoint-url", type=str, default=DEFAULT_ARK_URL)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning tokens.")
    parser.add_argument("--enable-web-search", action="store_true", help="Enable Ark web_search tool.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "llm_generated_benchmarks"),
    )
    parser.add_argument("--hc-normal", type=int, default=150, help="Who&When Hand-Crafted (50+ steps) normal trajectories.")
    parser.add_argument("--ag-normal", type=int, default=200, help="Who&When Algorithm-Generated (20+ steps) normal trajectories.")
    parser.add_argument("--hc-failure", type=int, default=50, help="Who&When Hand-Crafted (50+ steps) failure trajectories.")
    parser.add_argument("--ag-failure", type=int, default=75, help="Who&When Algorithm-Generated (20+ steps) failure trajectories.")
    parser.add_argument("--native-normal", type=int, default=350, help="Native SWE-bench/VitaBench/WebArena normal trajectories.")
    parser.add_argument("--native-failure", type=int, default=125, help="Native SWE-bench/VitaBench/WebArena failure trajectories.")
    parser.add_argument("--min-hc-steps", type=int, default=50)
    parser.add_argument("--min-ag-steps", type=int, default=20)
    parser.add_argument("--min-native-steps", type=int, default=20)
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
        hc_normal_count=args.hc_normal,
        ag_normal_count=args.ag_normal,
        hc_failure_count=args.hc_failure,
        ag_failure_count=args.ag_failure,
        native_normal_count=args.native_normal,
        native_failure_count=args.native_failure,
        min_hc_steps=args.min_hc_steps,
        min_ag_steps=args.min_ag_steps,
        min_native_steps=args.min_native_steps,
        workers=args.workers,
        verify_outcome=not args.no_verify,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
