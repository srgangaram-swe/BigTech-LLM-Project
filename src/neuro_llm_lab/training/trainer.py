"""Supervised training loop with checkpointing, AMP, early stopping, scheduling.

The trainer is deliberately framework-light (plain PyTorch) so the control flow
is transparent in interviews: forward, loss, backward, clip, step, schedule,
evaluate, checkpoint, early-stop. It supports CPU / CUDA / MPS transparently and
auto-disables mixed precision where it isn't beneficial.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from neuro_llm_lab.config import TrainingConfig
from neuro_llm_lab.env import amp_supported
from neuro_llm_lab.evaluation.metrics import classification_metrics
from neuro_llm_lab.logging_utils import get_logger
from neuro_llm_lab.training.callbacks import Checkpointer, EarlyStopping
from neuro_llm_lab.training.schedulers import build_optimizer, build_scheduler

logger = get_logger(__name__)


@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("nan")
    history: list[dict[str, float]] = field(default_factory=list)


class SupervisedTrainer:
    def __init__(
        self,
        model: nn.Module,
        cfg: TrainingConfig,
        device: torch.device,
        n_classes: int,
        class_weights: torch.Tensor | None = None,
        ckpt_dir: str | Path | None = None,
        run: Any | None = None,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.n_classes = n_classes
        self.run = run
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=cfg.label_smoothing,
        )
        self.use_amp = cfg.amp and amp_supported(device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.early = EarlyStopping(cfg.early_stopping_patience, cfg.monitor_mode)
        self.ckpt = Checkpointer(ckpt_dir, cfg.monitor, cfg.monitor_mode) if ckpt_dir else None
        self.state = TrainState()

    # ------------------------------------------------------------------ #
    def fit(self, loaders: dict[str, DataLoader]) -> TrainState:
        train_loader = loaders["train"]
        val_loader = loaders.get("val")
        optimizer = build_optimizer(self.model, self.cfg.lr, self.cfg.weight_decay)
        total_steps = self.cfg.epochs * max(1, len(train_loader))
        scheduler = build_scheduler(
            optimizer, self.cfg.scheduler, total_steps, self.cfg.warmup_ratio, self.cfg.lr
        )

        logger.info(
            "Training %s for %d epochs | device=%s amp=%s | %d train batches",
            self.model.__class__.__name__,
            self.cfg.epochs,
            self.device,
            self.use_amp,
            len(train_loader),
        )
        for epoch in range(1, self.cfg.epochs + 1):
            self.state.epoch = epoch
            train_loss = self._train_epoch(train_loader, optimizer, scheduler, epoch)
            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }

            if val_loader is not None:
                val_metrics, *_ = self._evaluate(val_loader, prefix="val_")
                metrics.update(val_metrics)
                monitor_value = metrics.get(self.cfg.monitor, float("nan"))
            else:
                monitor_value = -train_loss

            self.state.history.append(metrics)
            if self.run is not None:
                self.run.log_metrics(metrics, step=epoch)
            self._log_epoch(metrics)

            if self.ckpt is not None:
                self.ckpt.save(self.model, epoch, metrics, extra={"config": self.cfg.__dict__})

            improved = self.early.step(monitor_value)
            if improved:
                self.state.best_metric = monitor_value
            if self.early.should_stop:
                logger.info(
                    "Early stopping at epoch %d (best %s=%.4f)",
                    epoch,
                    self.cfg.monitor,
                    self.early.best,
                )
                break

        if self.ckpt is not None and self.ckpt.best_path.exists():
            self.ckpt.load_best(self.model, map_location=str(self.device))
            logger.info("Restored best checkpoint for evaluation")
        return self.state

    # ------------------------------------------------------------------ #
    def _train_epoch(self, loader, optimizer, scheduler, epoch: int) -> float:
        self.model.train()
        running, n = 0.0, 0
        device_type = self.device.type
        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False, dynamic_ncols=True)
        for x, y in pbar:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            if scheduler is not None:
                scheduler.step()
            self.state.global_step += 1
            running += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{running / max(1, n):.4f}")
        return running / max(1, n)

    @torch.no_grad()
    def _evaluate(self, loader, prefix: str = "val_"):
        self.model.eval()
        all_logits, all_y = [], []
        for x, y in loader:
            x = x.to(self.device)
            logits = self.model(x)
            all_logits.append(logits.float().cpu())
            all_y.append(y)
        logits = torch.cat(all_logits).numpy()
        y_true = torch.cat(all_y).numpy()
        proba = _softmax(logits)
        y_pred = proba.argmax(axis=1)
        metrics = classification_metrics(y_true, y_pred, proba, self.n_classes, prefix=prefix)
        return metrics, y_true, y_pred, proba

    @torch.no_grad()
    def evaluate(self, loader, prefix: str = "test_") -> dict[str, float]:
        metrics, *_ = self._evaluate(loader, prefix=prefix)
        return metrics

    @torch.no_grad()
    def predict(self, loader) -> dict[str, np.ndarray]:
        """Return predictions, probabilities, targets, and pooled embeddings."""
        self.model.eval()
        logits_l, y_l, emb_l = [], [], []
        has_embed = hasattr(self.model, "embed")
        for x, y in loader:
            x = x.to(self.device)
            logits_l.append(self.model(x).float().cpu())
            y_l.append(y)
            if has_embed:
                emb_l.append(self.model.embed(x).float().cpu())
        logits = torch.cat(logits_l).numpy()
        proba = _softmax(logits)
        out = {
            "y_true": torch.cat(y_l).numpy(),
            "y_pred": proba.argmax(axis=1),
            "proba": proba,
            "logits": logits,
        }
        if emb_l:
            out["embeddings"] = torch.cat(emb_l).numpy()
        return out

    def _log_epoch(self, metrics: dict[str, float]) -> None:
        msg = " | ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
            if k in ("epoch", "train_loss", "val_accuracy", "val_f1_macro", "lr")
        )
        logger.info(msg)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
