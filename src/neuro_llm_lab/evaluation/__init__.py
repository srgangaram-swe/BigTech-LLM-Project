"""Evaluation: classification metrics, representation probes, reconstruction."""

from neuro_llm_lab.evaluation.metrics import (
    aggregate_trial_predictions,
    classification_metrics,
    confusion,
    reconstruction_metrics,
    trial_level_metrics,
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
    "aggregate_trial_predictions",
    "trial_level_metrics",
    "linear_probe",
    "reduce_embeddings",
    "class_separability",
]
