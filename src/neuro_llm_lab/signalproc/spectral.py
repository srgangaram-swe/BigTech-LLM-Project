"""Spectral analysis: STFT spectrograms, Welch PSD, and band power."""

from __future__ import annotations

import numpy as np
from scipy.signal import stft, welch

# numpy>=2.0 renamed ``trapz`` to ``trapezoid`` (and removed ``trapz`` in 2.x).
# Support both old and new numpy without triggering the removed attribute.
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def spectrogram(
    x: np.ndarray, fs: float, nperseg: int = 64, noverlap: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-time Fourier transform magnitude.

    Parameters
    ----------
    x:
        1D signal of shape ``(n_samples,)`` (single channel).

    Returns
    -------
    (freqs, times, Sxx) where ``Sxx`` is the magnitude spectrogram
    ``(n_freqs, n_times)``.
    """
    x = np.asarray(x)
    nperseg = min(nperseg, x.shape[-1])
    if noverlap is None:
        noverlap = nperseg // 2
    freqs, times, Zxx = stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return freqs, times, np.abs(Zxx)


def power_spectral_density(
    x: np.ndarray, fs: float, nperseg: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density along the last axis.

    Returns ``(freqs, psd)`` where ``psd`` has the leading shape of ``x``.
    """
    x = np.asarray(x)
    if nperseg is None:
        nperseg = min(256, x.shape[-1])
    nperseg = min(nperseg, x.shape[-1])
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return freqs, psd


def band_power(
    x: np.ndarray, fs: float, band: tuple[float, float], nperseg: int | None = None
) -> np.ndarray:
    """Average power in a frequency band via Welch PSD integration.

    Returns an array with ``x``'s leading shape (one value per channel/trial).
    """
    freqs, psd = power_spectral_density(x, fs, nperseg=nperseg)
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return np.zeros(psd.shape[:-1])
    return _trapz(psd[..., mask], freqs[mask], axis=-1)


def relative_band_power(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float],
    total_band: tuple[float, float] = (1.0, 40.0),
) -> np.ndarray:
    """Band power normalized by total power in ``total_band``."""
    bp = band_power(x, fs, band)
    total = band_power(x, fs, total_band) + 1e-10
    return bp / total
