"""Attention-map extraction for the time-series transformer.

PyTorch's ``TransformerEncoderLayer`` discards attention weights on its fast
path. We temporarily patch ``MultiheadAttention.forward`` to request and capture
the per-layer attention so we can visualize which patches the CLS token attends
to — a lightweight interpretability tool.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def _capture_attention():
    captured: list[torch.Tensor] = []
    orig = torch.nn.MultiheadAttention.forward

    def patched(self, query, key, value, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        out, weights = orig(self, query, key, value, **kwargs)
        if weights is not None:
            captured.append(weights.detach())
        return out, weights

    torch.nn.MultiheadAttention.forward = patched  # type: ignore[assignment]
    try:
        yield captured
    finally:
        torch.nn.MultiheadAttention.forward = orig  # type: ignore[method-assign]


@torch.no_grad()
def collect_attention(model: torch.nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Run ``model`` on ``x`` and return a list of attention maps per layer.

    Each map has shape ``(B, N+1, N+1)`` (averaged over heads), where index 0 is
    the CLS token and 1..N are signal patches.
    """
    model.eval()
    with _capture_attention() as captured:
        encoder = getattr(model, "encode", None)
        if callable(encoder):
            encoder(x)
        else:  # pragma: no cover - fallback for non-transformer models
            model(x)
    return [w.cpu() for w in captured]


@torch.no_grad()
def cls_attention(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Return the last-layer CLS->patch attention, shape ``(B, N)`` (no CLS col)."""
    maps = collect_attention(model, x)
    if not maps:
        return None
    last = maps[-1]  # (B, N+1, N+1)
    return last[:, 0, 1:]
