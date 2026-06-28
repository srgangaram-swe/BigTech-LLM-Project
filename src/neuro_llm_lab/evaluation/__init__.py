"""Evaluation: classification metrics, representation probes, reconstruction."""

from neuro_llm_lab.evaluation.metrics import (
    classification_metrics,
    confusion,
    reconstruction_metrics,
)
from neuro_llm_lab.evaluation.probe import (
    class_separability,
    linear_probe,
    reduce_embeddings,
)

__all__ = [
    "classification_metrics",
    "confusion",
    "reconstruction_metrics",
    "linear_probe",
    "reduce_embeddings",
    "class_separability",
]
