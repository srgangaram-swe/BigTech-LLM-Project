"""Plotting utilities (matplotlib, Agg backend — safe for headless / CI)."""

from neuro_llm_lab.viz.plots import (
    plot_attention,
    plot_confusion_matrix,
    plot_embedding,
    plot_example_signals,
    plot_psd_by_class,
    plot_reconstruction,
    plot_spectrogram,
    plot_training_curves,
)

__all__ = [
    "plot_example_signals",
    "plot_spectrogram",
    "plot_psd_by_class",
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_embedding",
    "plot_reconstruction",
    "plot_attention",
]
