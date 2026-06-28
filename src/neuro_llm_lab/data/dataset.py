"""PyTorch ``Dataset`` / ``DataLoader`` adapters over windowed data."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from neuro_llm_lab.data.windowing import WindowedDataset


class WindowTorchDataset(Dataset):
    """Wraps a :class:`WindowedDataset` split as ``(signal, label)`` tensors.

    Signals are returned as ``(n_channels, window_size)`` float tensors and
    labels as scalar longs. Tensors are created lazily from a shared, contiguous
    numpy buffer to keep memory low.
    """

    def __init__(self, windowed: WindowedDataset, return_index: bool = False):
        self.X = np.ascontiguousarray(windowed.X, dtype=np.float32)
        self.y = np.ascontiguousarray(windowed.y, dtype=np.int64)
        self.trial_id = windowed.trial_id
        self.return_index = return_index
        self.classes = windowed.classes

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.X[idx])
        y = int(self.y[idx])
        if self.return_index:
            return x, y, idx
        return x, y


def compute_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights for imbalanced cross-entropy."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def make_dataloaders(
    windowed: WindowedDataset,
    batch_size: int,
    num_workers: int = 0,
    return_index: bool = False,
) -> dict[str, DataLoader]:
    """Build train/val/test dataloaders from a windowed dataset."""
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        sub = windowed.split(split)
        if sub.n_windows == 0:
            continue
        ds = WindowTorchDataset(sub, return_index=return_index)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            drop_last=False,
            pin_memory=False,
        )
    return loaders
