"""Representation-quality evaluation: linear probes, dimensionality reduction,
and class-separability metrics.

These quantify *how good the learned embeddings are*, independent of the
classification head — the key question for self-supervised pretraining.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def linear_probe(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    test_emb: np.ndarray,
    test_y: np.ndarray,
    max_iter: int = 1000,
    seed: int = 1337,
) -> dict[str, float]:
    """Fit a logistic regression on frozen embeddings and score it.

    A strong linear probe means the representation is linearly separable — the
    standard proxy for self-supervised representation quality.
    """
    scaler = StandardScaler().fit(train_emb)
    clf = LogisticRegression(max_iter=max_iter, C=1.0, random_state=seed)
    clf.fit(scaler.transform(train_emb), train_y)
    pred = clf.predict(scaler.transform(test_emb))
    return {
        "probe_accuracy": float(accuracy_score(test_y, pred)),
        "probe_f1_macro": float(f1_score(test_y, pred, average="macro", zero_division=0)),
    }


def reduce_embeddings(
    emb: np.ndarray, method: str = "pca", n_components: int = 2, **kwargs
) -> np.ndarray:
    """Project embeddings to 2D for visualization (PCA, or UMAP if installed)."""
    method = method.lower()
    if method == "umap":
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=kwargs.get("n_neighbors", 15),
                min_dist=kwargs.get("min_dist", 0.1),
                random_state=kwargs.get("seed", 1337),
            )
            return reducer.fit_transform(emb)
        except ImportError:
            method = "pca"  # graceful fallback
    from sklearn.decomposition import PCA

    return PCA(n_components=n_components, random_state=kwargs.get("seed", 1337)).fit_transform(emb)


def class_separability(emb: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Silhouette score + Fisher discriminant ratio of embeddings by class."""
    labels = np.asarray(labels)
    out: dict[str, float] = {}
    if len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
        try:
            out["silhouette"] = float(silhouette_score(emb, labels))
        except ValueError:
            out["silhouette"] = float("nan")
    else:
        out["silhouette"] = float("nan")
    out["fisher_ratio"] = float(_fisher_ratio(emb, labels))
    return out


def _fisher_ratio(emb: np.ndarray, labels: np.ndarray) -> float:
    """Ratio of between-class to within-class scatter (trace form)."""
    overall_mean = emb.mean(axis=0)
    between = 0.0
    within = 0.0
    for c in np.unique(labels):
        sel = emb[labels == c]
        mean_c = sel.mean(axis=0)
        between += sel.shape[0] * np.sum((mean_c - overall_mean) ** 2)
        within += np.sum((sel - mean_c) ** 2)
    return between / (within + 1e-12)
