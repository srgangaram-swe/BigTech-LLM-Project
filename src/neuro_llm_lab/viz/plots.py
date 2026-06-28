"""Figure generation for datasets, training, evaluation, and representations.

All functions save to a path and return it, so the report generator and CLI can
collect figures uniformly. The Agg backend is forced for headless environments.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from neuro_llm_lab.signalproc.spectral import (  # noqa: E402
    power_spectral_density,
    spectrogram,
)

_DPI = 120


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_example_signals(
    X: np.ndarray, y: np.ndarray, classes: list[str], fs: float, path, n_channels: int = 4
) -> Path:
    """Plot a few channels for one example trial per class."""
    uniq = np.unique(y)[: min(4, len(np.unique(y)))]
    fig, axes = plt.subplots(len(uniq), 1, figsize=(9, 2.2 * len(uniq)), sharex=True)
    axes = np.atleast_1d(axes)
    t = np.arange(X.shape[-1]) / fs
    for ax, cls in zip(axes, uniq, strict=False):
        idx = np.where(y == cls)[0][0]
        for ch in range(min(n_channels, X.shape[1])):
            ax.plot(t, X[idx, ch] + ch * 4.0, lw=0.8)
        ax.set_ylabel(classes[int(cls)])
        ax.set_yticks([])
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Example synthetic neural trials (one per class)")
    return _save(fig, path)


def plot_spectrogram(signal: np.ndarray, fs: float, path, title: str = "Spectrogram") -> Path:
    freqs, times, Sxx = spectrogram(signal, fs)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(times, freqs, 20 * np.log10(Sxx + 1e-8), shading="auto", cmap="magma")
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, min(60, fs / 2))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="power (dB)")
    return _save(fig, path)


def plot_psd_by_class(
    X: np.ndarray, y: np.ndarray, classes: list[str], fs: float, path, channel: int = 0
) -> Path:
    """Average PSD per class for a single channel (shows ERD spectral signature)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for cls in np.unique(y):
        sigs = X[y == cls, channel, :]
        freqs, psd = power_spectral_density(sigs, fs)
        ax.semilogy(freqs, psd.mean(axis=0), label=classes[int(cls)], lw=1.5)
    ax.set_xlim(0, min(45, fs / 2))
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power spectral density")
    ax.set_title(f"Average PSD by class (channel {channel})")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_training_curves(history: list[dict], path) -> Path:
    """Loss and validation metric curves over epochs."""
    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    if any("train_loss" in h for h in history):
        ax1.plot(epochs, [h.get("train_loss", np.nan) for h in history], "o-", label="train loss")
    if any("val_f1_macro" in h for h in history):
        ax1.plot(
            epochs, [h.get("val_f1_macro", np.nan) for h in history], "s-", label="val f1 (macro)"
        )
    ax1.set_xlabel("epoch")
    ax1.set_title("Training / validation")
    ax1.legend()
    ax1.grid(alpha=0.3)

    if any("val_accuracy" in h for h in history):
        ax2.plot(epochs, [h.get("val_accuracy", np.nan) for h in history], "d-", color="green")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val accuracy")
    ax2.set_title("Validation accuracy")
    ax2.grid(alpha=0.3)
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path, normalize: bool = True) -> Path:
    mat = cm.astype(float)
    if normalize:
        mat = mat / (mat.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1 if normalize else mat.max())
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] > 0.5 else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def plot_embedding(
    emb2d: np.ndarray, labels: np.ndarray, classes: list[str], path, title="Embeddings"
) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for cls in np.unique(labels):
        sel = labels == cls
        ax.scatter(emb2d[sel, 0], emb2d[sel, 1], s=12, alpha=0.6, label=classes[int(cls)])
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(markerscale=2)
    return _save(fig, path)


def plot_reconstruction(original: np.ndarray, recon: np.ndarray, path, channel: int = 0) -> Path:
    """Overlay original vs reconstructed signal for one window/channel."""
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(original[channel], label="original", lw=1.4)
    ax.plot(recon[channel], label="reconstruction", lw=1.4, ls="--")
    ax.set_title(f"Masked reconstruction (channel {channel})")
    ax.set_xlabel("sample")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_attention(attn: np.ndarray, path, title: str = "CLS attention over patches") -> Path:
    """Heatmap of CLS->patch attention across a batch of windows.

    ``attn`` has shape ``(B, N)``.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(attn, aspect="auto", cmap="viridis")
    ax.set_xlabel("patch index")
    ax.set_ylabel("window")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="attention weight")
    return _save(fig, path)
