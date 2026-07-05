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


def aggregate_trial_predictions(
    window_proba: np.ndarray,
    window_trial_ids: np.ndarray,
    window_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool per-window class probabilities into one prediction per trial.

    A real BCI makes a decision per *trial*, not per 0.5 s window, so we average
    the softmax probabilities of every window that belongs to a trial. This is a
    small ensemble that both raises accuracy and makes the deep models directly
    comparable to the trial-level classical baseline.

    Returns ``(trial_ids, y_true_trial, y_pred_trial, proba_trial)``.
    """
    window_proba = np.asarray(window_proba)
    window_trial_ids = np.asarray(window_trial_ids)
    window_labels = np.asarray(window_labels)
    if window_proba.ndim != 2:
        raise ValueError("window_proba must be a 2D array of shape (n_windows, n_classes)")
    if window_trial_ids.shape[0] != window_proba.shape[0]:
        raise ValueError("window_trial_ids length must match window_proba rows")
    if window_labels.shape[0] != window_proba.shape[0]:
        raise ValueError("window_labels length must match window_proba rows")
    if window_proba.shape[0] == 0:
        raise ValueError("cannot aggregate zero window predictions")
    trial_ids = np.unique(window_trial_ids)
    n_classes = window_proba.shape[1]
    proba_trial = np.zeros((len(trial_ids), n_classes), dtype=np.float64)
    y_true_trial = np.zeros(len(trial_ids), dtype=np.int64)
    for i, tid in enumerate(trial_ids):
        sel = window_trial_ids == tid
        proba_trial[i] = window_proba[sel].mean(axis=0)
        labels = window_labels[sel]
        if np.unique(labels).size != 1:
            raise ValueError(f"trial {tid!r} has inconsistent window labels")
        y_true_trial[i] = int(labels[0])
    y_pred_trial = proba_trial.argmax(axis=1)
    return trial_ids, y_true_trial, y_pred_trial, proba_trial


def trial_level_metrics(
    window_proba: np.ndarray,
    window_trial_ids: np.ndarray,
    window_labels: np.ndarray,
    n_classes: int,
    prefix: str = "trial_",
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Classification metrics after pooling window probabilities per trial.

    Returns ``(metrics, y_true_trial, y_pred_trial)``.
    """
    _, y_true, y_pred, proba = aggregate_trial_predictions(
        window_proba, window_trial_ids, window_labels
    )
    metrics = classification_metrics(y_true, y_pred, proba, n_classes, prefix=prefix)
    return metrics, y_true, y_pred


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
