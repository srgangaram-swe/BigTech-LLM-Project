"""Trial segmentation into fixed-length sliding windows.

Deep models consume short windows rather than whole trials, which (a) increases
effective sample count, (b) bounds sequence length for the transformer, and
(c) mirrors the sliding-window inference a real online BCI decoder performs.

Each window inherits its parent trial's label and split, plus an
``is_artifact`` flag derived from the per-sample artifact mask so downstream
code can optionally exclude contaminated windows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuro_llm_lab.config import PreprocessConfig
from neuro_llm_lab.data.synthetic import RawDataset
from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class WindowedDataset:
    """Windowed samples ready for a torch ``Dataset``."""

    X: np.ndarray  # (n_windows, n_channels, window_size) float32
    y: np.ndarray  # (n_windows,) int64
    splits: np.ndarray  # (n_windows,) <U5
    trial_id: np.ndarray  # (n_windows,) int
    is_artifact: np.ndarray  # (n_windows,) bool
    fs: float
    classes: list[str]
    channel_names: list[str]
    window_size: int
    window_stride: int

    @property
    def n_windows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    def split(self, name: str) -> WindowedDataset:
        idx = np.where(self.splits == name)[0]
        return WindowedDataset(
            X=self.X[idx],
            y=self.y[idx],
            splits=self.splits[idx],
            trial_id=self.trial_id[idx],
            is_artifact=self.is_artifact[idx],
            fs=self.fs,
            classes=self.classes,
            channel_names=self.channel_names,
            window_size=self.window_size,
            window_stride=self.window_stride,
        )


def _window_starts(n_samples: int, window: int, stride: int) -> list[int]:
    if window > n_samples:
        raise ValueError(f"window_size {window} > trial length {n_samples}")
    starts = list(range(0, n_samples - window + 1, stride))
    if not starts:
        starts = [0]
    return starts


def window_dataset(ds: RawDataset, cfg: PreprocessConfig) -> WindowedDataset:
    """Slice every trial into overlapping windows."""
    window = cfg.window_size
    stride = cfg.window_stride
    starts = _window_starts(ds.n_samples, window, stride)

    xs, ys, sp, tid, art = [], [], [], [], []
    artifact_frac_thresh = 0.1
    for i in range(ds.n_trials):
        trial = ds.X[i]
        mask = ds.artifact_mask[i]
        for s in starts:
            seg = trial[:, s : s + window]
            win_artifact = mask[s : s + window].mean() > artifact_frac_thresh
            if cfg.drop_artifact_windows and win_artifact:
                continue
            xs.append(seg)
            ys.append(ds.y[i])
            sp.append(ds.splits[i])
            tid.append(i)
            art.append(win_artifact)

    X = np.asarray(xs, dtype=np.float32)
    out = WindowedDataset(
        X=X,
        y=np.asarray(ys, dtype=np.int64),
        splits=np.asarray(sp).astype("<U5"),
        trial_id=np.asarray(tid, dtype=np.int64),
        is_artifact=np.asarray(art, dtype=bool),
        fs=ds.fs,
        classes=list(ds.classes),
        channel_names=list(ds.channel_names),
        window_size=window,
        window_stride=stride,
    )
    logger.info(
        "Windowed %d trials -> %d windows (%d ch x %d samples, stride %d)",
        ds.n_trials,
        out.n_windows,
        out.n_channels,
        window,
        stride,
    )
    return out
