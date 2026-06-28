"""Signal-processing toolbox: filters, spectral analysis, features, artifacts."""

from neuro_llm_lab.signalproc.artifacts import (
    detect_artifacts,
    estimate_snr,
    zscore_artifact_mask,
)
from neuro_llm_lab.signalproc.features import (
    extract_trial_features,
    feature_names,
    rolling_window_features,
)
from neuro_llm_lab.signalproc.filters import bandpass_filter, highpass_filter, notch_filter
from neuro_llm_lab.signalproc.spectral import band_power, power_spectral_density, spectrogram

__all__ = [
    "bandpass_filter",
    "highpass_filter",
    "notch_filter",
    "spectrogram",
    "power_spectral_density",
    "band_power",
    "extract_trial_features",
    "feature_names",
    "rolling_window_features",
    "detect_artifacts",
    "estimate_snr",
    "zscore_artifact_mask",
]
