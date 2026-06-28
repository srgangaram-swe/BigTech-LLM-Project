"""Handcrafted feature extraction for the classical ML baseline.

For each trial we compute a compact set of per-channel time- and
frequency-domain descriptors that are standard in the BCI / EEG literature:

* band powers (delta, theta, mu/alpha, beta, low-gamma),
* time-domain statistics (variance, RMS, line length, zero-crossing rate),
* Hjorth parameters (activity, mobility, complexity),
* spectral entropy.

These are concatenated across channels into a single feature vector per trial,
giving the classical model a strong, interpretable baseline to beat.
"""

from __future__ import annotations

import numpy as np

from neuro_llm_lab.signalproc.spectral import band_power, power_spectral_density

# Canonical neural bands (Hz). Mu/alpha and beta carry the motor-imagery signal.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

_TIME_FEATS = ["var", "rms", "line_length", "zcr"]
_HJORTH_FEATS = ["hjorth_activity", "hjorth_mobility", "hjorth_complexity"]
_SPECTRAL_FEATS = ["spectral_entropy"]
_PER_CHANNEL = list(BANDS) + _TIME_FEATS + _HJORTH_FEATS + _SPECTRAL_FEATS


def feature_names(n_channels: int) -> list[str]:
    """Names aligned with the columns produced by :func:`extract_trial_features`."""
    return [f"ch{ch}_{feat}" for ch in range(n_channels) for feat in _PER_CHANNEL]


def hjorth_parameters(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hjorth activity, mobility, complexity along the last axis."""
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0 = np.var(x, axis=-1) + 1e-12
    var1 = np.var(dx, axis=-1) + 1e-12
    var2 = np.var(ddx, axis=-1) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + 1e-12)
    return activity, mobility, complexity


def spectral_entropy(x: np.ndarray, fs: float) -> np.ndarray:
    """Normalized Shannon entropy of the power spectrum (last axis)."""
    _, psd = power_spectral_density(x, fs)
    psd = psd / (psd.sum(axis=-1, keepdims=True) + 1e-12)
    ent = -np.sum(psd * np.log(psd + 1e-12), axis=-1)
    return ent / np.log(psd.shape[-1] + 1e-12)


def zero_crossing_rate(x: np.ndarray) -> np.ndarray:
    """Fraction of sign changes along the last axis."""
    signs = np.sign(x)
    signs[signs == 0] = 1
    return np.mean(np.abs(np.diff(signs, axis=-1)) > 0, axis=-1)


def _trial_channel_features(trial: np.ndarray, fs: float) -> np.ndarray:
    """Feature matrix ``(n_channels, n_features_per_channel)`` for one trial."""
    n_ch = trial.shape[0]
    feats = []
    for name, band in BANDS.items():
        feats.append(np.log(band_power(trial, fs, band) + 1e-10))
        _ = name
    var = np.var(trial, axis=-1)
    rms = np.sqrt(np.mean(trial**2, axis=-1))
    line_length = np.sum(np.abs(np.diff(trial, axis=-1)), axis=-1)
    zcr = zero_crossing_rate(trial)
    act, mob, comp = hjorth_parameters(trial)
    sent = spectral_entropy(trial, fs)

    stacked = np.stack(
        feats + [var, rms, line_length, zcr, act, mob, comp, sent], axis=1
    )  # (n_ch, n_feat)
    assert stacked.shape == (n_ch, len(_PER_CHANNEL))
    return stacked


def extract_trial_features(X: np.ndarray, fs: float) -> np.ndarray:
    """Extract a flat feature vector per trial.

    Parameters
    ----------
    X:
        Array ``(n_trials, n_channels, n_samples)``.

    Returns
    -------
    Array ``(n_trials, n_channels * n_features_per_channel)``.
    """
    X = np.asarray(X)
    if X.ndim == 2:  # single trial
        X = X[None]
    out = np.stack([_trial_channel_features(trial, fs).reshape(-1) for trial in X], axis=0)
    return out.astype(np.float32)


def rolling_window_features(x: np.ndarray, window: int, stride: int, fs: float) -> np.ndarray:
    """Compute band-power features over sliding windows of a single channel.

    Returns ``(n_windows, n_bands)`` — useful for time-resolved feature plots.
    """
    x = np.asarray(x)
    n = x.shape[-1]
    starts = range(0, max(1, n - window + 1), stride)
    rows = []
    for s in starts:
        seg = x[..., s : s + window]
        rows.append([band_power(seg, fs, b) for b in BANDS.values()])
    return np.asarray(rows, dtype=np.float32)


def wavelet_features(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> np.ndarray:
    """Optional discrete wavelet energy features (requires PyWavelets).

    Returns per-level log-energy for the last axis. Raises a clear error if the
    optional dependency is missing so callers can degrade gracefully.
    """
    try:
        import pywt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "wavelet_features requires PyWavelets. Install with: pip install '.[wavelet]'"
        ) from exc

    coeffs = pywt.wavedec(x, wavelet, level=level, axis=-1)
    energies = [np.log(np.mean(c**2, axis=-1) + 1e-10) for c in coeffs]
    return np.stack(energies, axis=-1)
