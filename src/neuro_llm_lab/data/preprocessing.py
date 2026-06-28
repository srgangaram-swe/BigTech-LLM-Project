"""Preprocessing: notch + bandpass filtering and channel normalization.

Normalization statistics are fit on the **training split only** and applied to
val/test — the standard guard against information leakage. The fitted
:class:`Normalizer` is returned so it can be persisted with the model and
reused at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuro_llm_lab.config import PreprocessConfig
from neuro_llm_lab.data.synthetic import RawDataset
from neuro_llm_lab.logging_utils import get_logger
from neuro_llm_lab.signalproc.filters import bandpass_filter, notch_filter

logger = get_logger(__name__)


@dataclass
class Normalizer:
    """Per-channel affine normalizer fit on training data."""

    center: np.ndarray  # (n_channels,)
    scale: np.ndarray  # (n_channels,)
    method: str

    def transform(self, X: np.ndarray) -> np.ndarray:
        c = self.center[None, :, None]
        s = self.scale[None, :, None]
        return ((X - c) / s).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        return cls(np.asarray(d["center"]), np.asarray(d["scale"]), d["method"])


def fit_normalizer(X_train: np.ndarray, method: str = "zscore") -> Normalizer:
    """Fit a per-channel normalizer on training trials ``(n, n_ch, n_samples)``."""
    # Collapse trials & time -> per-channel statistics.
    flat = X_train.transpose(1, 0, 2).reshape(X_train.shape[1], -1)
    if method == "zscore":
        center = flat.mean(axis=1)
        scale = flat.std(axis=1) + 1e-8
    elif method == "robust":
        center = np.median(flat, axis=1)
        mad = np.median(np.abs(flat - center[:, None]), axis=1)
        scale = 1.4826 * mad + 1e-8
    elif method == "none":
        center = np.zeros(X_train.shape[1])
        scale = np.ones(X_train.shape[1])
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    return Normalizer(center.astype(np.float32), scale.astype(np.float32), method)


def filter_trials(X: np.ndarray, fs: float, cfg: PreprocessConfig) -> np.ndarray:
    """Apply notch then bandpass filtering to every trial/channel."""
    out = np.asarray(X, dtype=np.float64)
    if cfg.notch_hz and cfg.notch_hz > 0:
        out = notch_filter(out, cfg.notch_hz, fs, q=cfg.notch_q)
    lo, hi = cfg.bandpass
    hi = min(hi, fs / 2.0 - 1e-3)
    out = bandpass_filter(out, lo, hi, fs, order=cfg.bandpass_order)
    return out.astype(np.float32)


def preprocess_dataset(ds: RawDataset, cfg: PreprocessConfig) -> tuple[RawDataset, Normalizer]:
    """Filter + normalize a raw dataset.

    Returns a new :class:`RawDataset` (same shapes/metadata) and the fitted
    :class:`Normalizer`.
    """
    logger.info(
        "Preprocessing: notch=%.0fHz bandpass=%s normalize=%s",
        cfg.notch_hz,
        cfg.bandpass,
        cfg.normalize,
    )
    Xf = filter_trials(ds.X, ds.fs, cfg)
    train_idx = ds.split_indices("train")
    normalizer = fit_normalizer(Xf[train_idx], cfg.normalize)
    Xn = normalizer.transform(Xf)

    processed = RawDataset(
        X=Xn,
        y=ds.y.copy(),
        splits=ds.splits.copy(),
        metadata=ds.metadata.copy(),
        artifact_mask=ds.artifact_mask.copy(),
        fs=ds.fs,
        classes=list(ds.classes),
        channel_names=list(ds.channel_names),
    )
    return processed, normalizer
