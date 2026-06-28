"""Training callbacks: early stopping and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Parameters
    ----------
    patience:
        Epochs with no improvement before stopping.
    mode:
        ``max`` for metrics where higher is better (F1), ``min`` for losses.
    min_delta:
        Minimum change to count as an improvement.
    """

    def __init__(self, patience: int = 6, mode: str = "max", min_delta: float = 1e-4):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: float | None = None
        self.num_bad = 0
        self.should_stop = False

    def _is_better(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float) -> bool:
        """Update with the latest metric; return True if it improved."""
        improved = self._is_better(value)
        if improved:
            self.best = value
            self.num_bad = 0
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
        return improved


class Checkpointer:
    """Saves ``best`` and ``last`` checkpoints with full training provenance."""

    def __init__(self, ckpt_dir: str | Path, monitor: str = "val_f1_macro", mode: str = "max"):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.best_value: float | None = None
        self.best_path = self.ckpt_dir / "best.pt"
        self.last_path = self.ckpt_dir / "last.pt"

    def _is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value > self.best_value if self.mode == "max" else value < self.best_value

    def save(
        self,
        model: torch.nn.Module,
        epoch: int,
        metrics: dict[str, float],
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Always save ``last``; save ``best`` when the monitored metric improves.

        Returns True if this was a new best.
        """
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "metrics": metrics,
            "monitor": self.monitor,
            **(extra or {}),
        }
        torch.save(payload, self.last_path)
        value = metrics.get(self.monitor)
        is_best = value is not None and self._is_better(value)
        if is_best:
            self.best_value = value
            torch.save(payload, self.best_path)
            logger.info(
                "New best %s=%.4f (epoch %d) -> %s", self.monitor, value, epoch, self.best_path
            )
        return is_best

    def load_best(self, model: torch.nn.Module, map_location: str = "cpu") -> dict[str, Any]:
        """Load the best checkpoint weights into ``model`` and return its payload."""
        path = self.best_path if self.best_path.exists() else self.last_path
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model_state"])
        return payload
