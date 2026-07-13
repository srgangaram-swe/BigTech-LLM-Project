"""SynaptiCast — neural telemetry decoding and forecasting.

A research platform that bridges neural signal processing and modern
transformer / LLM-style representation learning. It provides:

* reproducible synthetic neural-style time-series generation,
* a signal-processing toolbox (filters, spectral analysis, features, artifacts),
* classical, convolutional, and transformer models,
* self-supervised pretraining (masked modeling, contrastive, next-window),
* a PyTorch training stack with checkpointing, AMP, early stopping, and
* evaluation, visualization, experiment tracking, and report generation.

The public surface is intentionally small; submodules are imported lazily to
keep ``import neuro_llm_lab`` cheap (no torch import unless models are used).
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = ["__version__"]
