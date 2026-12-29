"""Neural modules for DUOTRACE: Semantic Fusion, Tree-LSTM / baseline Encoders, and VAE."""

from duotrace.models.encoders import (
    ChildSumTreeLSTMEncoder,
    GATEncoder,
    MLPEncoder,
    SequentialTransformerEncoder,
    TreeTransformerEncoder,
    build_encoder,
)
from duotrace.models.fusion import SemanticFusion
from duotrace.models.vae import DuoTraceVAE, VAEForwardOutput

__all__ = [
    "ChildSumTreeLSTMEncoder",
    "DuoTraceVAE",
    "GATEncoder",
    "MLPEncoder",
    "SemanticFusion",
    "SequentialTransformerEncoder",
    "TreeTransformerEncoder",
    "VAEForwardOutput",
    "build_encoder",
]
