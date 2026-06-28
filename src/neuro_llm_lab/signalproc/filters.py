"""Digital filters for neural time-series.

All filters operate along the last axis and accept arrays of any leading shape
(``(n_samples,)``, ``(n_channels, n_samples)``, or
``(n_trials, n_channels, n_samples)``). Zero-phase ``filtfilt`` is used so the
filtered signal stays time-aligned with events — important for trial
segmentation and decoding.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def _validate_band(low: float, high: float, fs: float) -> tuple[float, float]:
    nyq = fs / 2.0
    if not (0 < low < high < nyq):
        raise ValueError(
            f"Invalid band ({low}, {high}) for fs={fs} (Nyquist={nyq}); require 0<low<high<Nyquist"
        )
    return low, high


def bandpass_filter(
    x: np.ndarray, low: float, high: float, fs: float, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter.

    Uses second-order sections (SOS) for numerical stability at higher orders.
    """
    low, high = _validate_band(low, high, fs)
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    padlen = 3 * (sos.shape[0])
    if x.shape[-1] <= padlen:
        # Fall back to a shorter pad for very short windows.
        return sosfiltfilt(sos, x, axis=-1, padlen=max(0, x.shape[-1] - 1))
    return sosfiltfilt(sos, x, axis=-1)


def highpass_filter(x: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth highpass (e.g. to remove slow drift)."""
    nyq = fs / 2.0
    if not (0 < cutoff < nyq):
        raise ValueError(f"cutoff {cutoff} must be in (0, {nyq})")
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1, padlen=min(3 * sos.shape[0], x.shape[-1] - 1))


def lowpass_filter(x: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth lowpass (anti-alias / smoothing)."""
    nyq = fs / 2.0
    if not (0 < cutoff < nyq):
        raise ValueError(f"cutoff {cutoff} must be in (0, {nyq})")
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1, padlen=min(3 * sos.shape[0], x.shape[-1] - 1))


def notch_filter(x: np.ndarray, freq: float, fs: float, q: float = 30.0) -> np.ndarray:
    """Zero-phase IIR notch to suppress mains line noise (50/60 Hz)."""
    nyq = fs / 2.0
    if not (0 < freq < nyq):
        # Nothing to do if the line frequency is out of band.
        return np.asarray(x)
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, x, axis=-1, padlen=min(3 * max(len(a), len(b)), x.shape[-1] - 1))
