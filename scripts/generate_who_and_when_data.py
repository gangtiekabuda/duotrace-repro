"""CLI script to batch-synthesize and save Who&When-style Normal + Annotated Failure datasets locally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from duotrace.data.who_and_when_synthesizer import generate_full_who_and_when_style_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locally synthesize Who&When-format normal training & annotated failure test trajectories."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "synthetic_who_and_when"),
    )
    parser.add_argument(
        "--real-who-and-when-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "who_and_when"),
    )
    parser.add_argument("--handcraft-normals", type=int, default=300)
    parser.add_argument("--automated-normals", type=int, default=620)
    parser.add_argument("--handcraft-failures", type=int, default=58)
    parser.add_argument("--automated-failures", type=int, default=126)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    real_dir = Path(args.real_who_and_when_dir) if args.real_who_and_when_dir else None
    if real_dir is not None and not real_dir.exists():
        real_dir = None

    manifest = generate_full_who_and_when_style_dataset(
        output_dir=args.output_dir,
        real_who_and_when_dir=real_dir,
        num_handcraft_normals=args.handcraft_normals,
        num_automated_normals=args.automated_normals,
        num_handcraft_failures=args.handcraft_failures,
        num_automated_failures=args.automated_failures,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
