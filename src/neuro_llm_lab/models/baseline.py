"""Classical ML baseline over handcrafted signal features.

Wraps a scikit-learn estimator (logistic regression / random forest / gradient
boosting) behind a small, picklable interface with standardization built in.
This is the interpretable, fast-to-train reference point every deep model must
justify itself against.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ALGOS = {
    "logreg": lambda seed: LogisticRegression(max_iter=2000, C=1.0),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=300, max_depth=None, n_jobs=-1, random_state=seed
    ),
    "gboost": lambda seed: GradientBoostingClassifier(random_state=seed),
}


class ClassicalBaseline:
    """A standardize-then-classify pipeline on handcrafted features."""

    def __init__(self, algo: str = "random_forest", seed: int = 1337):
        if algo not in _ALGOS:
            raise ValueError(f"Unknown baseline_algo '{algo}'. Choose from {list(_ALGOS)}")
        self.algo = algo
        self.seed = seed
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", _ALGOS[algo](seed)),
            ]
        )
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ClassicalBaseline:
        self.pipeline.fit(X, y)
        self.classes_ = self.pipeline.named_steps["clf"].classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray | None:
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            return clf.feature_importances_
        if hasattr(clf, "coef_"):
            return np.abs(clf.coef_).mean(axis=0)
        return None

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: str | Path) -> ClassicalBaseline:
        with open(path, "rb") as fh:
            return pickle.load(fh)
