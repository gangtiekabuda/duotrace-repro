"""Trajectory data structures, structural unrolling, augmentation, and synthetic data."""

from duotrace.data.augmentation import (
    LLMOutcomeVerifiedReplayer,
    SourceTask,
    build_augmented_training_set,
    consolidate_near_duplicates,
    extract_root_to_node_paths,
)
from duotrace.data.synthetic import generate_synthetic_benchmark
from duotrace.data.trajectory import (
    StepNode,
    Trajectory,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
    structural_unroll,
)
from duotrace.data.who_and_when import (
    extract_pre_mistake_normal_prefixes,
    load_who_and_when_dataset,
)
from duotrace.data.who_and_when_synthesizer import (
    generate_full_who_and_when_style_dataset,
)

__all__ = [
    "LLMOutcomeVerifiedReplayer",
    "SourceTask",
    "StepNode",
    "Trajectory",
    "build_augmented_training_set",
    "consolidate_near_duplicates",
    "extract_pre_mistake_normal_prefixes",
    "extract_root_to_node_paths",
    "generate_full_who_and_when_style_dataset",
    "generate_synthetic_benchmark",
    "load_trajectories_jsonl",
    "load_who_and_when_dataset",
    "save_trajectories_jsonl",
    "structural_unroll",
]
