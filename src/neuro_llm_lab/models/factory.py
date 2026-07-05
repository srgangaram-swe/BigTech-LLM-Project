"""Factory helpers that turn a :class:`ModelConfig` into a torch module."""

from __future__ import annotations

from torch import nn

from neuro_llm_lab.config import ModelConfig
from neuro_llm_lab.models.cnn import CNN1D
from neuro_llm_lab.models.transformer import TimeSeriesTransformer


def build_deep_model(
    cfg: ModelConfig, n_channels: int, window_size: int, n_classes: int
) -> nn.Module:
    """Instantiate the CNN or transformer described by ``cfg``."""
    if cfg.kind == "cnn":
        return CNN1D(
            n_channels=n_channels,
            window_size=window_size,
            n_classes=n_classes,
            channels=list(cfg.cnn_channels),
            kernel=cfg.cnn_kernel,
            dropout=cfg.dropout,
            use_lstm=cfg.use_lstm,
            lstm_hidden=cfg.lstm_hidden,
            d_model=cfg.d_model,
        )
    if cfg.kind == "transformer":
        return TimeSeriesTransformer(
            n_channels=n_channels,
            window_size=window_size,
            n_classes=n_classes,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_mult=cfg.ffn_mult,
            patch_size=cfg.patch_size,
            patch_stride=cfg.patch_stride,
            dropout=cfg.dropout,
            pos_encoding=cfg.pos_encoding,
            max_patches=cfg.max_patches,
            reconstruction_head=cfg.reconstruction_head,
            conv_stem=cfg.conv_stem,
            encoder_type=cfg.encoder_type,
            stochastic_depth=cfg.stochastic_depth,
        )
    raise ValueError(f"build_deep_model does not support kind={cfg.kind!r}")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count (trainable) parameters."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
