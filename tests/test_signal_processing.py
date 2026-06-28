from __future__ import annotations

import numpy as np

from neuro_llm_lab.signalproc.artifacts import (
    artifact_detection_metrics,
    detect_artifacts,
    estimate_snr,
)
from neuro_llm_lab.signalproc.features import extract_trial_features, rolling_window_features
from neuro_llm_lab.signalproc.filters import bandpass_filter, notch_filter
from neuro_llm_lab.signalproc.spectral import power_spectral_density, spectrogram


def test_bandpass_filter_preserves_in_band_energy():
    fs = 200.0
    t = np.arange(0, 2.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 10 * t) + 0.7 * np.sin(2 * np.pi * 60 * t)

    y = bandpass_filter(x, 8.0, 12.0, fs, order=3)
    freqs, psd = power_spectral_density(y, fs)
    p10 = psd[np.argmin(np.abs(freqs - 10.0))]
    p60 = psd[np.argmin(np.abs(freqs - 60.0))]

    assert p10 > 20 * p60


def test_notch_filter_suppresses_line_noise():
    fs = 256.0
    t = np.arange(0, 2.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 60 * t) + 0.1 * np.sin(2 * np.pi * 10 * t)

    y = notch_filter(x, 60.0, fs, q=30.0)
    _, before = power_spectral_density(x, fs)
    freqs, after = power_spectral_density(y, fs)
    idx = np.argmin(np.abs(freqs - 60.0))

    assert after[idx] < before[idx] * 0.2


def test_spectral_and_feature_shapes():
    fs = 128.0
    x = np.random.default_rng(0).normal(size=(3, 4, 128))

    freqs, times, sxx = spectrogram(x[0, 0], fs)
    features = extract_trial_features(x, fs)
    rolling = rolling_window_features(x[0, 0], window=32, stride=16, fs=fs)

    assert freqs.ndim == 1
    assert times.ndim == 1
    assert sxx.shape == (len(freqs), len(times))
    assert features.shape[0] == 3
    assert rolling.ndim == 2


def test_artifact_detection_and_snr_metrics():
    fs = 128.0
    x = np.zeros((2, 4, 128), dtype=float)
    x[0, 0, 50] = 100.0
    gt = np.zeros((2, 128), dtype=bool)
    gt[0, 50] = True

    pred, flags = detect_artifacts(x, z_thresh=5.0)
    metrics = artifact_detection_metrics(pred, gt)

    assert pred.shape == gt.shape
    assert flags.tolist() == [True, False]
    assert metrics["artifact_recall"] == 1.0
    assert np.isfinite(estimate_snr(np.random.default_rng(1).normal(size=(4, 128)), fs))
