"""Artifact detection and signal-quality estimation."""

from __future__ import annotations

import numpy as np


def zscore_artifact_mask(x: np.ndarray, z_thresh: float = 6.0) -> np.ndarray:
    """Per-sample artifact mask via robust z-score across channels.

    A sample is flagged if any channel exceeds ``z_thresh`` robust standard
    deviations (median / MAD) from its channel median.

    Parameters
    ----------
    x:
        Array ``(n_channels, n_samples)`` for one trial.

    Returns
    -------
    Bool array ``(n_samples,)``.
    """
    x = np.asarray(x)
    med = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=-1, keepdims=True) + 1e-8
    robust_z = 0.6745 * (x - med) / mad  # 0.6745 ~ normal consistency constant
    return np.any(np.abs(robust_z) > z_thresh, axis=0)


def detect_artifacts(X: np.ndarray, z_thresh: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Detect artifacts across a batch of trials.

    Returns ``(sample_mask, trial_flag)`` where ``sample_mask`` is
    ``(n_trials, n_samples)`` and ``trial_flag`` is ``(n_trials,)`` (True if the
    trial contains any flagged sample).
    """
    X = np.asarray(X)
    if X.ndim == 2:
        X = X[None]
    masks = np.stack([zscore_artifact_mask(trial, z_thresh) for trial in X], axis=0)
    return masks, masks.any(axis=-1)


def estimate_snr(x: np.ndarray, fs: float, signal_band: tuple[float, float] = (8.0, 30.0)) -> float:
    """Estimate SNR (dB) as in-band power over out-of-band power.

    A pragmatic proxy: power inside the sensorimotor band vs. the rest of the
    spectrum (excluding DC). Operates on a single trial ``(n_channels, n_samples)``
    or a single channel ``(n_samples,)``.
    """
    from neuro_llm_lab.signalproc.spectral import power_spectral_density

    freqs, psd = power_spectral_density(x, fs)
    in_band = (freqs >= signal_band[0]) & (freqs <= signal_band[1])
    out_band = (freqs > 0) & ~in_band
    psd_mean = psd.reshape(-1, psd.shape[-1]).mean(axis=0) if psd.ndim > 1 else psd
    sig = psd_mean[in_band].sum()
    noise = psd_mean[out_band].sum() + 1e-12
    return float(10.0 * np.log10((sig + 1e-12) / noise))


def artifact_detection_metrics(predicted: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    """Precision/recall/F1/accuracy of per-sample artifact detection."""
    pred = np.asarray(predicted).astype(bool).reshape(-1)
    gt = np.asarray(ground_truth).astype(bool).reshape(-1)
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "artifact_precision": precision,
        "artifact_recall": recall,
        "artifact_f1": f1,
        "artifact_accuracy": accuracy,
    }
