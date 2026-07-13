"""A time-series transformer encoder for neural windows.

Architecture (a ViT/BERT hybrid adapted to multichannel signals):

    (B, C, T) --patchify--> (B, N, d) --+CLS --+pos--> TransformerEncoder
        -> CLS embedding -> classification head
        -> patch tokens  -> reconstruction head (masked modeling)
        -> CLS embedding -> projection head (contrastive)

The same backbone serves three regimes:

* **supervised** classification (``mode="classify"``),
* **masked reconstruction** pretraining (``mode="reconstruct"`` + a patch mask),
* **embedding extraction** for linear probes / visualization (``embed``).

This mirrors the modern recipe of pretrain-then-finetune used for LLMs, applied
to neural signals — exactly the transfer-learning story a BCI decoder wants.
"""

from __future__ import annotations

import torch
from torch import nn

from neuro_llm_lab.models.heads import (
    ClassificationHead,
    ConvTokenizer,
    PatchEmbed,
    ProjectionHead,
    ReconstructionHead,
    build_positional_encoding,
)


class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        n_channels: int,
        window_size: int,
        n_classes: int,
        d_model: int = 96,
        n_heads: int = 6,
        n_layers: int = 4,
        ffn_mult: int = 4,
        patch_size: int = 16,
        patch_stride: int = 16,
        dropout: float = 0.1,
        pos_encoding: str = "sincos",
        max_patches: int = 64,
        reconstruction_head: bool = True,
        conv_stem: bool = True,
        proj_dim: int = 64,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.d_model = d_model
        self.conv_stem = ConvTokenizer(n_channels, kernel=7, dropout=dropout) if conv_stem else None
        self.patch_embed = PatchEmbed(n_channels, patch_size, patch_stride, d_model)
        self.n_patches = self.patch_embed.num_patches(window_size)
        if self.n_patches > max_patches:
            raise ValueError(
                f"window produces {self.n_patches} patches > max_patches={max_patches}; "
                "increase model.max_patches or patch_stride"
            )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        # +1 for the CLS position.
        self.pos_enc = build_positional_encoding(pos_encoding, d_model, max_patches + 1)
        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # norm_first encoders don't benefit from nested-tensor fast path; disable
        # it to avoid a noisy UserWarning and keep behaviour deterministic.
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

        self.classifier = ClassificationHead(d_model, n_classes, dropout)
        self.recon_head = (
            ReconstructionHead(d_model, self.patch_embed.patch_dim) if reconstruction_head else None
        )
        self.projector = ProjectionHead(d_model, proj_dim)

    # ------------------------------------------------------------------ #
    # Core encoder
    # ------------------------------------------------------------------ #
    def encode(
        self,
        x: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the encoder.

        Returns ``(cls_embedding, patch_tokens, raw_patches)``.
        ``patch_mask`` (B, N) bool marks patches to replace with the mask token.
        When ``causal`` is true, token ``i`` cannot attend to later patches.
        """
        if self.conv_stem is not None:
            # The standard stem uses centered convolutions and is intentionally
            # bidirectional for classification/reconstruction. Bypass it for
            # autoregressive objectives so boundary samples cannot leak from a
            # future patch into its predecessor.
            token_source = x if causal else self.conv_stem(x)
            tokens, _ = self.patch_embed(token_source)
            raw_patches = self.patch_embed.unfold(x)
        else:
            tokens, raw_patches = self.patch_embed(x)  # (B, N, d), (B, N, patch_dim)
        b, n, _ = tokens.shape
        if patch_mask is not None:
            mask_tokens = self.mask_token.expand(b, n, -1)
            tokens = torch.where(patch_mask.unsqueeze(-1), mask_tokens, tokens)

        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)  # (B, N+1, d)
        seq = self.pos_enc(seq)
        seq = self.input_dropout(seq)
        attention_mask = None
        if causal:
            sequence_length = seq.shape[1]
            attention_mask = torch.triu(
                torch.ones(
                    sequence_length,
                    sequence_length,
                    dtype=torch.bool,
                    device=seq.device,
                ),
                diagonal=1,
            )
        encoded = self.encoder(seq, mask=attention_mask)
        encoded = self.norm(encoded)
        return encoded[:, 0], encoded[:, 1:], raw_patches

    # ------------------------------------------------------------------ #
    # Task-specific forwards
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Supervised classification logits ``(B, n_classes)``."""
        cls, _, _ = self.encode(x)
        return self.classifier(cls)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled CLS embedding (no grad) for probes / viz."""
        cls, _, _ = self.encode(x)
        return cls

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized projection for contrastive learning."""
        cls, _, _ = self.encode(x)
        z = self.projector(cls)
        return nn.functional.normalize(z, dim=-1)

    def masked_reconstruct(
        self, x: torch.Tensor, patch_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct masked patches.

        Returns ``(reconstruction, target)`` each ``(B, N, patch_dim)``. Loss
        should be computed on masked positions only.
        """
        if self.recon_head is None:
            raise RuntimeError("Model built without a reconstruction head")
        _, patch_tokens, raw_patches = self.encode(x, patch_mask=patch_mask)
        recon = self.recon_head(patch_tokens)
        return recon, raw_patches

    def next_window_predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal next-patch prediction target/prediction pair.

        Predict patch ``i+1`` from the representation at patch ``i``. Returns
        ``(pred[:, :-1], target[:, 1:])``.
        """
        if self.recon_head is None:
            raise RuntimeError("Model built without a reconstruction head")
        if self.patch_embed.patch_stride < self.patch_embed.patch_size:
            raise RuntimeError(
                "next-window prediction requires non-overlapping patches; "
                "set patch_stride >= patch_size"
            )
        # Without the causal mask, patch i can attend directly to its i+1
        # target and the objective is invalid as a forecasting benchmark.
        _, patch_tokens, raw_patches = self.encode(x, causal=True)
        pred = self.recon_head(patch_tokens)
        return pred[:, :-1], raw_patches[:, 1:]
