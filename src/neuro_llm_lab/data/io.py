"""Persistence for raw and processed datasets with reproducible versioning.

A dataset is saved as a small directory:

    <name>/
        manifest.json      # format, sampling rate, classes, shapes, fingerprint
        metadata.parquet   # trial-level table
        arrays.<ext>       # X / y / splits / artifact_mask in the chosen format

The *fingerprint* is a stable hash of the :class:`DataConfig`, giving content
addressable versioning: regenerating with the same config yields the same id,
and any change to generation parameters produces a new one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuro_llm_lab.config import DataConfig
from neuro_llm_lab.data.synthetic import RawDataset
from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)

_ARRAY_KEYS = ("X", "y", "splits", "artifact_mask")


def dataset_fingerprint(cfg: DataConfig) -> str:
    """Stable 12-char content hash of the generation config."""
    payload = json.dumps(asdict(cfg), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _manifest(ds: RawDataset, cfg: DataConfig, fmt: str) -> dict[str, Any]:
    return {
        "format": fmt,
        "fingerprint": dataset_fingerprint(cfg),
        "fs": ds.fs,
        "classes": ds.classes,
        "channel_names": ds.channel_names,
        "shape": list(ds.X.shape),
        "n_trials": ds.n_trials,
        "config": asdict(cfg),
    }


def save_raw_dataset(
    ds: RawDataset, out_dir: str | Path, fmt: str = "hdf5", cfg: DataConfig | None = None
) -> Path:
    """Persist a :class:`RawDataset`; returns the output directory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg is None:  # reconstruct a minimal config for the manifest/fingerprint
        cfg = DataConfig(
            n_trials=ds.n_trials,
            n_channels=ds.n_channels,
            fs=ds.fs,
            trial_seconds=ds.n_samples / ds.fs,
            classes=ds.classes,
        )

    ds.metadata.to_parquet(out_dir / "metadata.parquet", index=False)

    if fmt == "hdf5":
        _save_hdf5(ds, out_dir / "arrays.h5")
    elif fmt == "npz":
        np.savez_compressed(
            out_dir / "arrays.npz",
            X=ds.X,
            y=ds.y,
            splits=ds.splits,
            artifact_mask=ds.artifact_mask,
        )
    elif fmt == "parquet":
        _save_parquet_arrays(ds, out_dir)
    elif fmt == "torch":
        _save_torch(ds, out_dir / "arrays.pt")
    else:
        raise ValueError(f"Unknown storage format: {fmt}")

    manifest = _manifest(ds, cfg, fmt)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Saved dataset (%s, fp=%s) -> %s", fmt, manifest["fingerprint"], out_dir)
    return out_dir


def load_raw_dataset(in_dir: str | Path) -> RawDataset:
    """Load a dataset previously written by :func:`save_raw_dataset`."""
    in_dir = Path(in_dir)
    manifest = json.loads((in_dir / "manifest.json").read_text())
    fmt = manifest["format"]
    metadata = pd.read_parquet(in_dir / "metadata.parquet")

    if fmt == "hdf5":
        arrays = _load_hdf5(in_dir / "arrays.h5")
    elif fmt == "npz":
        npz = np.load(in_dir / "arrays.npz", allow_pickle=False)
        arrays = {k: npz[k] for k in _ARRAY_KEYS}
    elif fmt == "parquet":
        arrays = _load_parquet_arrays(in_dir, manifest)
    elif fmt == "torch":
        arrays = _load_torch(in_dir / "arrays.pt")
    else:
        raise ValueError(f"Unknown storage format: {fmt}")

    return RawDataset(
        X=np.asarray(arrays["X"], dtype=np.float32),
        y=np.asarray(arrays["y"], dtype=np.int64),
        splits=np.asarray(arrays["splits"]).astype("<U5"),
        metadata=metadata,
        artifact_mask=np.asarray(arrays["artifact_mask"], dtype=bool),
        fs=float(manifest["fs"]),
        classes=list(manifest["classes"]),
        channel_names=list(manifest["channel_names"]),
    )


# --------------------------------------------------------------------------- #
# Format backends
# --------------------------------------------------------------------------- #


def _save_hdf5(ds: RawDataset, path: Path) -> None:
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=ds.X, compression="gzip", compression_opts=4)
        f.create_dataset("y", data=ds.y)
        f.create_dataset("splits", data=ds.splits.astype("S5"))
        f.create_dataset("artifact_mask", data=ds.artifact_mask, compression="gzip")


def _load_hdf5(path: Path) -> dict[str, np.ndarray]:
    import h5py

    with h5py.File(path, "r") as f:
        return {
            "X": f["X"][:],
            "y": f["y"][:],
            "splits": np.char.decode(f["splits"][:].astype("S5"), "utf-8"),
            "artifact_mask": f["artifact_mask"][:],
        }


def _save_torch(ds: RawDataset, path: Path) -> None:
    import torch

    torch.save(
        {
            "X": torch.from_numpy(ds.X),
            "y": torch.from_numpy(ds.y),
            "splits": [str(value) for value in ds.splits],
            "artifact_mask": torch.from_numpy(ds.artifact_mask),
        },
        path,
    )


def _load_torch(path: Path) -> dict[str, np.ndarray]:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "X": blob["X"].numpy(),
        "y": blob["y"].numpy(),
        "splits": np.asarray(blob["splits"]),
        "artifact_mask": blob["artifact_mask"].numpy(),
    }


def _save_parquet_arrays(ds: RawDataset, out_dir: Path) -> None:
    """Store signals as a tidy wide table (one row per trial x channel)."""
    n_t, n_c, n_s = ds.X.shape
    flat = ds.X.reshape(n_t * n_c, n_s)
    cols = {f"s{j}": flat[:, j] for j in range(n_s)}
    df = pd.DataFrame(cols)
    df.insert(0, "trial_id", np.repeat(np.arange(n_t), n_c))
    df.insert(1, "channel", np.tile(np.arange(n_c), n_t))
    df.to_parquet(out_dir / "signals.parquet", index=False)

    pd.DataFrame({"trial_id": np.arange(n_t), "y": ds.y, "split": ds.splits}).to_parquet(
        out_dir / "labels.parquet", index=False
    )
    pd.DataFrame(ds.artifact_mask).to_parquet(out_dir / "artifact_mask.parquet", index=False)


def _load_parquet_arrays(in_dir: Path, manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    n_t, n_c, n_s = manifest["shape"]
    sig = pd.read_parquet(in_dir / "signals.parquet")
    sample_cols = [c for c in sig.columns if c.startswith("s")]
    X = sig[sample_cols].to_numpy(dtype=np.float32).reshape(n_t, n_c, n_s)
    labels = pd.read_parquet(in_dir / "labels.parquet")
    mask = pd.read_parquet(in_dir / "artifact_mask.parquet").to_numpy(dtype=bool)
    return {
        "X": X,
        "y": labels["y"].to_numpy(),
        "splits": labels["split"].to_numpy(),
        "artifact_mask": mask,
    }
