"""1D CNN and CNN-LSTM baselines for neural time-series classification.

Stacked temporal convolutions act as learnable band-pass filter banks over the
multichannel input; an optional BiLSTM captures longer-range temporal
dependencies before global pooling and classification. This is the standard,
strong deep baseline the transformer is benchmarked against.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dropout: float):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1D(nn.Module):
    """Temporal CNN (optionally CNN-LSTM) over ``(B, C, T)`` windows."""

    def __init__(
        self,
        n_channels: int,
        window_size: int,
        n_classes: int,
        channels: list[int] | None = None,
        kernel: int = 7,
        dropout: float = 0.1,
        use_lstm: bool = True,
        lstm_hidden: int = 96,
        d_model: int = 96,
    ):
        super().__init__()
        channels = channels or [32, 64, 96]
        blocks = []
        in_ch = n_channels
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, kernel, dropout))
            in_ch = out_ch
        self.conv = nn.Sequential(*blocks)
        feat_ch = channels[-1]

        self.use_lstm = use_lstm
        if use_lstm:
            self.lstm = nn.LSTM(
                feat_ch,
                lstm_hidden,
                batch_first=True,
                bidirectional=True,
            )
            self.embed_dim = lstm_hidden * 2
        else:
            self.embed_dim = feat_ch
        self.proj = nn.Linear(self.embed_dim, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return a pooled ``d_model`` embedding for probes / visualization."""
        h = self.conv(x)  # (B, F, T')
        if self.use_lstm:
            h = h.transpose(1, 2)  # (B, T', F)
            h, _ = self.lstm(h)
            h = h.mean(dim=1)  # temporal average pool
        else:
            h = h.mean(dim=-1)
        return self.proj(h)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encode(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))
