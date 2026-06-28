# Signal Processing

The signal-processing layer provides practical utilities used in neural decoding pipelines.

## Filtering

- Zero-phase Butterworth bandpass filtering.
- High-pass and low-pass helpers.
- IIR notch filtering for mains noise.
- Shape-generic implementations that operate along the last axis.

## Features

The classical baseline uses handcrafted features that are common in EEG/BCI work:

- Delta, theta, mu, beta, and low-gamma band powers.
- Variance, RMS, line length, and zero-crossing rate.
- Hjorth activity, mobility, and complexity.
- Spectral entropy.
- Optional wavelet energy features.

## Artifact and quality utilities

- Robust z-score artifact masks.
- Batch artifact detection.
- Per-sample artifact precision, recall, F1, and accuracy.
- SNR estimation through sensorimotor-band power versus out-of-band power.

The important engineering point is leakage control: normalization statistics are fit only on the training split and then applied to validation/test data.
