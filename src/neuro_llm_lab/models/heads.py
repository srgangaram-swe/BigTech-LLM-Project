"""Reusable network components: positional encodings, patch embedding, heads."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Classic fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = self.get_buffer("pe")
        return x + pe[:, : x.size(1)]


class LearnedPositionalEncoding(nn.Module):
    """Trainable absolute positional embeddings."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos[:, : x.size(1)]


def build_positional_encoding(kind: str, d_model: int, max_len: int) -> nn.Module:
    if kind == "sincos":
        return SinusoidalPositionalEncoding(d_model, max_len)
    if kind == "learned":
        return LearnedPositionalEncoding(d_model, max_len)
    raise ValueError(f"Unknown positional encoding: {kind}")


class PatchEmbed(nn.Module):
    """Turn a multichannel window into a sequence of patch tokens.

    A *patch* is a short slice of all channels over ``patch_size`` timesteps,
    flattened and linearly projected to ``d_model`` — the time-series analogue
    of ViT image patches / LLM tokens.
    """

    def __init__(self, n_channels: int, patch_size: int, patch_stride: int, d_model: int):
        super().__init__()
        self.n_channels = n_channels
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.patch_dim = n_channels * patch_size
        self.proj = nn.Linear(self.patch_dim, d_model)

    def num_patches(self, n_samples: int) -> int:
        return (n_samples - self.patch_size) // self.patch_stride + 1

    def unfold(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, C, T) -> flattened patches ``(B, N, C*patch_size)``."""
        patches = x.unfold(dimension=2, size=self.patch_size, step=self.patch_stride)
        b, c, n, p = patches.shape
        return patches.permute(0, 2, 1, 3).reshape(b, n, c * p)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x``: (B, C, T) -> (tokens (B, N, d_model), raw_patches (B, N, C*P))."""
        flat = self.unfold(x)
        return self.proj(flat), flat


class ConvTokenizer(nn.Module):
    """Depthwise-separable temporal conv front-end applied before patchifying.

    A small convolutional stem gives the transformer a strong local inductive
    bias for signals (as in wav2vec / Conformer front-ends), letting attention
    focus on longer-range structure. It preserves ``(B, C, T)`` shape so the raw
    reconstruction target is unchanged.
    """

    def __init__(self, n_channels: int, kernel: int = 7, dropout: float = 0.0):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, n_channels, kernel, padding=pad, groups=n_channels),
            nn.Conv1d(n_channels, n_channels, 1),
            nn.GELU(),
            nn.BatchNorm1d(n_channels),
            nn.Conv1d(n_channels, n_channels, kernel, padding=pad, groups=n_channels),
            nn.Conv1d(n_channels, n_channels, 1),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)  # residual: stem refines, never destroys, the signal


class ClassificationHead(nn.Module):
    """LayerNorm -> dropout -> linear classifier on a pooled embedding."""

    def __init__(self, d_model: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.norm(x)))


class ReconstructionHead(nn.Module):
    """Per-token linear decoder mapping patch tokens back to raw patches."""

    def __init__(self, d_model: int, patch_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, patch_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(tokens))


class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning (SimCLR-style)."""

    def __init__(self, d_model: int, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
