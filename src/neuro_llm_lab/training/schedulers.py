"""Learning-rate schedulers with linear warmup."""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, OneCycleLR


def build_scheduler(
    optimizer: Optimizer,
    name: str,
    total_steps: int,
    warmup_ratio: float = 0.05,
    max_lr: float | None = None,
) -> LRScheduler | None:
    """Build a per-step scheduler.

    * ``cosine`` — linear warmup then cosine decay to ~0.
    * ``onecycle`` — torch's OneCycleLR.
    * ``none`` — constant LR (returns ``None``).
    """
    name = (name or "none").lower()
    total_steps = max(1, total_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    if name == "none":
        return None
    if name == "onecycle":
        lr = max_lr or optimizer.param_groups[0]["lr"]
        return OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps, pct_start=warmup_ratio)
    if name == "cosine":

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / float(warmup_steps)
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        return LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"Unknown scheduler: {name}")


def build_optimizer(
    model: torch.nn.Module, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    """AdamW with no weight decay on norms / biases (standard transformer recipe)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
