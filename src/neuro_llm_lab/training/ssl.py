"""Self-supervised pretraining for the time-series transformer.

Three LLM-inspired objectives share the same backbone:

* **masked** — BERT/MAE-style: mask a fraction of patches and reconstruct the
  raw signal at the masked positions (masked time-series modeling).
* **next_window** — GPT-style causal prediction of patch ``i+1`` from patch
  ``i`` (autoregressive next-window modeling).
* **contrastive** — SimCLR-style NT-Xent between two augmented views of each
  window, learning augmentation-invariant representations.

After pretraining, the encoder is fine-tuned (or linearly probed) for
classification — the pretrain → finetune transfer recipe at the heart of modern
representation learning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from neuro_llm_lab.config import SSLConfig, TrainingConfig
from neuro_llm_lab.env import amp_supported
from neuro_llm_lab.logging_utils import get_logger
from neuro_llm_lab.training.schedulers import build_optimizer, build_scheduler

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Masking & augmentation utilities
# --------------------------------------------------------------------------- #


def make_patch_mask(
    batch: int, n_patches: int, mask_ratio: float, mask_span: int, generator: torch.Generator
) -> torch.Tensor:
    """Span-based boolean mask ``(B, N)`` with ~``mask_ratio`` patches masked."""
    mask = torch.zeros(batch, n_patches, dtype=torch.bool)
    n_mask = max(1, int(round(mask_ratio * n_patches)))
    span = max(1, mask_span)
    for b in range(batch):
        masked = 0
        guard = 0
        while masked < n_mask and guard < 10 * n_patches:
            start = int(torch.randint(0, n_patches, (1,), generator=generator).item())
            end = min(n_patches, start + span)
            newly = (~mask[b, start:end]).sum().item()
            mask[b, start:end] = True
            masked += int(newly)
            guard += 1
    return mask


def augment_window(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Stochastic augmentation for contrastive views.

    Combines additive Gaussian noise, random temporal masking, channel dropout,
    and amplitude scaling — all label-preserving for neural signals. Random
    tensors are drawn on CPU with the supplied generator (deterministic) then
    moved to ``x``'s device so this works on CPU, CUDA, and MPS alike.
    """
    b, c, t = x.shape
    dev = x.device
    out = x.clone()
    # additive noise
    out = out + 0.1 * torch.randn(x.shape, generator=generator).to(dev)
    # amplitude scaling
    scale = (0.8 + 0.4 * torch.rand(b, 1, 1, generator=generator)).to(dev)
    out = out * scale
    # temporal masking
    span = max(1, t // 8)
    start = int(torch.randint(0, max(1, t - span), (1,), generator=generator).item())
    out[:, :, start : start + span] = 0.0
    # channel dropout
    keep = (torch.rand(b, c, 1, generator=generator) > 0.1).float().to(dev)
    out = out * keep
    return out


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Normalized temperature-scaled cross-entropy (SimCLR) loss."""
    b = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)  # (2B, d), assumed L2-normalized
    sim = z @ z.t() / temperature  # (2B, 2B)
    self_mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
    sim.masked_fill_(self_mask, float("-inf"))
    # positive pairs: i <-> i+B
    targets = torch.arange(2 * b, device=z.device)
    targets = (targets + b) % (2 * b)
    return F.cross_entropy(sim, targets)


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #


class SSLTrainer:
    """Pretrains a :class:`TimeSeriesTransformer` with a chosen SSL objective."""

    def __init__(
        self,
        model: torch.nn.Module,
        ssl_cfg: SSLConfig,
        train_cfg: TrainingConfig,
        device: torch.device,
        run: Any | None = None,
        ckpt_dir: str | Path | None = None,
        seed: int = 1337,
    ):
        self.model = model.to(device)
        self.ssl = ssl_cfg
        self.cfg = train_cfg
        self.device = device
        self.run = run
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        self.use_amp = train_cfg.amp and amp_supported(device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.generator = torch.Generator().manual_seed(seed)
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def fit(self, loaders: dict[str, DataLoader]) -> dict[str, float]:
        loader = loaders["train"]
        optimizer = build_optimizer(self.model, self.cfg.lr, self.cfg.weight_decay)
        total_steps = self.ssl.epochs * max(1, len(loader))
        scheduler = build_scheduler(
            optimizer, self.cfg.scheduler, total_steps, self.cfg.warmup_ratio, self.cfg.lr
        )

        logger.info(
            "SSL pretraining objective=%s mask_ratio=%.2f for %d epochs (device=%s)",
            self.ssl.objective,
            self.ssl.mask_ratio,
            self.ssl.epochs,
            self.device,
        )
        last: dict[str, float] = {}
        for epoch in range(1, self.ssl.epochs + 1):
            loss = self._epoch(loader, optimizer, scheduler, epoch)
            last = {"ssl_loss": loss, "epoch": epoch}
            if self.run is not None:
                self.run.log_metrics({"ssl_loss": loss}, step=epoch)
            logger.info("SSL epoch %d | loss=%.4f", epoch, loss)

        if self.ckpt_dir is not None:
            path = self.ckpt_dir / "pretrained.pt"
            torch.save({"model_state": self.model.state_dict(), "ssl": self.ssl.__dict__}, path)
            logger.info("Saved pretrained encoder -> %s", path)
        return last

    def _epoch(self, loader, optimizer, scheduler, epoch: int) -> float:
        self.model.train()
        running, n = 0.0, 0
        device_type = self.device.type
        pbar = tqdm(loader, desc=f"ssl {epoch}", leave=False, dynamic_ncols=True)
        for x, _ in pbar:
            x = x.to(self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, enabled=self.use_amp):
                loss = self._compute_loss(x)
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            if scheduler is not None:
                scheduler.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{running / max(1, n):.4f}")
        return running / max(1, n)

    def _compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        model: Any = self.model
        objective = self.ssl.objective
        if objective == "masked":
            return self._masked_loss(x)
        if objective == "next_window":
            pred, target = model.next_window_predict(x)
            return F.mse_loss(pred, target)
        if objective == "contrastive":
            return self._contrastive_loss(x)
        raise ValueError(f"Unknown SSL objective: {objective}")

    def _masked_loss(self, x: torch.Tensor) -> torch.Tensor:
        model: Any = self.model
        n_patches = int(model.n_patches)
        mask = make_patch_mask(
            x.size(0), n_patches, self.ssl.mask_ratio, self.ssl.mask_span, self.generator
        ).to(self.device)
        recon, target = model.masked_reconstruct(x, mask)
        diff2 = (recon - target) ** 2  # (B, N, patch_dim)
        m = mask.unsqueeze(-1).float()
        return (diff2 * m).sum() / (m.sum() * recon.size(-1) + 1e-8)

    def _contrastive_loss(self, x: torch.Tensor) -> torch.Tensor:
        model: Any = self.model
        v1 = augment_window(x, self.generator)
        v2 = augment_window(x, self.generator)
        z1 = model.project(v1)
        z2 = model.project(v2)
        return nt_xent_loss(z1, z2, self.ssl.contrastive_temp)
