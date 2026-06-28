"""Classification, reconstruction, and signal-quality metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    n_classes: int | None = None,
    prefix: str = "",
) -> dict[str, float]:
    """Compute the standard classification metric bundle.

    Returns accuracy, macro/weighted F1, macro precision/recall, and (if
    probabilities are supplied) one-vs-rest macro ROC-AUC. Keys are optionally
    prefixed (e.g. ``val_``) for logging.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc_ovr"] = _safe_roc_auc(y_true, y_proba, n_classes)
    return {f"{prefix}{k}": v for k, v in metrics.items()}


def _safe_roc_auc(y_true: np.ndarray, y_proba: np.ndarray, n_classes: int | None) -> float:
    """ROC-AUC that degrades gracefully when a class is absent from ``y_true``."""
    classes = np.unique(y_true)
    if n_classes is None:
        n_classes = y_proba.shape[1]
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        if len(classes) < n_classes:
            # Restrict to present classes to avoid sklearn errors.
            return float(
                roc_auc_score(
                    y_true,
                    y_proba[:, classes],
                    multi_class="ovr",
                    average="macro",
                    labels=classes,
                )
            )
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix with a fixed label set (rows=true, cols=pred)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def reconstruction_metrics(
    recon: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None, prefix: str = ""
) -> dict[str, float]:
    """MSE / MAE and a normalized error for (masked) signal reconstruction."""
    recon = np.asarray(recon, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        recon = recon[mask]
        target = target[mask]
    err = recon - target
    mse = float(np.mean(err**2)) if err.size else 0.0
    mae = float(np.mean(np.abs(err))) if err.size else 0.0
    var = float(np.var(target)) + 1e-12
    return {
        f"{prefix}mse": mse,
        f"{prefix}mae": mae,
        f"{prefix}nmse": mse / var,  # normalized MSE (1.0 ~ predicting the mean)
        f"{prefix}r2": 1.0 - mse / var,
    }


def spectral_distance(recon: np.ndarray, target: np.ndarray, fs: float) -> float:
    """Mean L2 distance between log power spectra of recon vs. target.

    Inputs are flattened channel-major and compared along the last axis.
    """
    from neuro_llm_lab.signalproc.spectral import power_spectral_density

    _, p_recon = power_spectral_density(recon, fs)
    _, p_target = power_spectral_density(target, fs)
    lr = np.log(p_recon + 1e-10)
    lt = np.log(p_target + 1e-10)
    return float(np.sqrt(np.mean((lr - lt) ** 2)))
