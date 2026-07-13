"""Causal neural telemetry forecasting and response decoding.

The model in this module deliberately keeps two information paths separate:

* the forecaster sees pre-command context and the requested command;
* the response decoder sees a post-command response, never context or command
  metadata.

That separation makes the simulated closed-loop question falsifiable.  A
forecast is useful only when it both resembles the future signal and can be
decoded as the command that was intended to produce it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class ForecastDistribution:
    """Heteroscedastic Gaussian forecast in normalized signal units."""

    mean: Tensor
    log_variance: Tensor

    @property
    def variance(self) -> Tensor:
        """Elementwise positive forecast variance."""
        return self.log_variance.exp()


@dataclass(frozen=True, slots=True)
class NeuralTelemetryOutput:
    """Typed output for a causal forecast and its semantic decodes."""

    forecast: ForecastDistribution
    forecast_response_logits: Tensor
    observed_response_logits: Tensor | None = None

    @property
    def forecast_mean(self) -> Tensor:
        """Convenience alias for the forecast mean."""
        return self.forecast.mean

    @property
    def forecast_log_variance(self) -> Tensor:
        """Convenience alias for the bounded forecast log-variance."""
        return self.forecast.log_variance

    @property
    def forecast_variance(self) -> Tensor:
        """Convenience alias for positive forecast variance."""
        return self.forecast.variance

    @property
    def response_logits(self) -> Tensor | None:
        """Alias for the future-only observed-response decode."""
        return self.observed_response_logits

    @property
    def round_trip_logits(self) -> Tensor:
        """Alias for the command decoded from the forecasted response."""
        return self.forecast_response_logits


class _ChannelAwareSignalFeatures(nn.Module):
    """Extract explicit temporal and spectral features per named channel."""

    _N_TEMPORAL_FEATURES = 7

    def __init__(self, n_channels: int, hidden_dim: int, n_spectral_bands: int) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_spectral_bands = n_spectral_bands
        raw_features = self._N_TEMPORAL_FEATURES + n_spectral_bands
        self.feature_projection = nn.Sequential(
            nn.Linear(raw_features, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        # Channel embeddings preserve spatial identity even though the same
        # feature projection is shared across electrodes.
        self.channel_embedding = nn.Parameter(torch.empty(n_channels, hidden_dim))
        nn.init.normal_(self.channel_embedding, mean=0.0, std=0.02)

    def forward(self, signal: Tensor) -> Tensor:
        """Return flattened channel-aware temporal/spectral features."""
        if signal.ndim != 3:
            raise ValueError("signal must have shape (batch, channels, samples)")
        if signal.shape[1] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} channels, received {signal.shape[1]}")
        if signal.shape[2] < 1:
            raise ValueError("signal must contain at least one sample")

        first = signal[..., :1]
        last = signal[..., -1:]
        mean = signal.mean(dim=-1, keepdim=True)
        standard_deviation = signal.std(dim=-1, unbiased=False, keepdim=True)
        root_mean_square = signal.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        if signal.shape[-1] > 1:
            difference = signal.diff(dim=-1)
            mean_difference = difference.mean(dim=-1, keepdim=True)
            difference_rms = difference.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        else:
            mean_difference = torch.zeros_like(mean)
            difference_rms = torch.zeros_like(mean)
        temporal = torch.cat(
            (
                mean,
                standard_deviation,
                root_mean_square,
                first,
                last,
                mean_difference,
                difference_rms,
            ),
            dim=-1,
        )

        spectrum = torch.fft.rfft(signal, dim=-1)
        log_power = torch.log1p(spectrum.real.square() + spectrum.imag.square())
        spectral = F.adaptive_avg_pool1d(
            log_power.reshape(-1, 1, log_power.shape[-1]), self.n_spectral_bands
        ).reshape(signal.shape[0], self.n_channels, self.n_spectral_bands)

        features = self.feature_projection(torch.cat((temporal, spectral), dim=-1))
        features = features + self.channel_embedding.unsqueeze(0)
        return features.flatten(start_dim=1)


class NeuralTelemetryCodec(nn.Module):
    """Compact causal forecaster with an independent response decoder.

    Parameters are intentionally modest so a complete experiment can run on a
    laptop CPU.  ``forecast`` is causal by API construction: it accepts only
    pre-command context and a command.  ``decode_response`` independently
    assesses whether a future response carries command-specific information.
    """

    def __init__(
        self,
        n_channels: int,
        n_commands: int,
        context_samples: int,
        future_samples: int,
        *,
        hidden_dim: int = 32,
        command_dim: int = 12,
        n_spectral_bands: int = 4,
        min_log_variance: float = -7.0,
        max_log_variance: float = 3.0,
    ) -> None:
        super().__init__()
        for name, value in {
            "n_channels": n_channels,
            "n_commands": n_commands,
            "context_samples": context_samples,
            "future_samples": future_samples,
            "hidden_dim": hidden_dim,
            "command_dim": command_dim,
            "n_spectral_bands": n_spectral_bands,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if n_commands < 2:
            raise ValueError("n_commands must be at least two")
        if (
            not math.isfinite(min_log_variance)
            or not math.isfinite(max_log_variance)
            or not min_log_variance < max_log_variance
        ):
            raise ValueError("log-variance bounds must be finite with minimum less than maximum")

        self.n_channels = n_channels
        self.n_commands = n_commands
        self.context_samples = context_samples
        self.future_samples = future_samples
        self.min_log_variance = float(min_log_variance)
        self.max_log_variance = float(max_log_variance)

        feature_width = n_channels * hidden_dim
        self.context_features = _ChannelAwareSignalFeatures(
            n_channels, hidden_dim, n_spectral_bands
        )
        self.response_features = _ChannelAwareSignalFeatures(
            n_channels, hidden_dim, n_spectral_bands
        )
        self.command_embedding = nn.Embedding(n_commands, command_dim)

        joint_width = hidden_dim + command_dim
        self.context_projection = nn.Sequential(
            nn.Linear(feature_width, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.forecast_trunk = nn.Sequential(
            nn.Linear(joint_width, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        forecast_values = n_channels * future_samples
        # A shared linear phase-continuation path treats channels as additional
        # training examples and preserves the complete pre-command waveform.
        # The nonlinear trunk then learns command-conditioned residual dynamics.
        self.phase_forecaster = nn.Linear(context_samples, future_samples, bias=False)
        nn.init.zeros_(self.phase_forecaster.weight)
        self.command_template = nn.Embedding(n_commands, forecast_values)
        nn.init.zeros_(self.command_template.weight)
        self.mean_head = nn.Linear(hidden_dim, forecast_values)
        self.log_variance_head = nn.Linear(hidden_dim, forecast_values)
        self.response_decoder = nn.Sequential(
            # Fuse absolute response features with an affine-invariant view.
            # Absolute band power carries useful command information while the
            # normalized view reduces subject/session gain sensitivity.
            nn.Linear(2 * feature_width, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_commands),
        )

    def _validate_context_and_command(self, context: Tensor, command: Tensor) -> None:
        if context.ndim != 3:
            raise ValueError("context must have shape (batch, channels, samples)")
        expected = (self.n_channels, self.context_samples)
        if tuple(context.shape[1:]) != expected:
            raise ValueError(f"expected context trailing shape {expected}, got {context.shape[1:]}")
        if command.ndim != 1 or command.shape[0] != context.shape[0]:
            raise ValueError("command must have shape (batch,)")
        if command.dtype != torch.long:
            raise TypeError("command must have dtype torch.int64")
        if command.numel() and (
            int(command.min().detach()) < 0 or int(command.max().detach()) >= self.n_commands
        ):
            raise ValueError("command contains an index outside the configured command range")

    def _validate_response(self, response: Tensor) -> None:
        if response.ndim != 3:
            raise ValueError("response must have shape (batch, channels, samples)")
        expected = (self.n_channels, self.future_samples)
        if tuple(response.shape[1:]) != expected:
            raise ValueError(
                f"expected response trailing shape {expected}, got {response.shape[1:]}"
            )

    def forecast(self, context: Tensor, command: Tensor) -> ForecastDistribution:
        """Forecast a response from strictly pre-command context and command."""
        self._validate_context_and_command(context, command)
        encoded_context = self.context_projection(self.context_features(context))
        command_features = self.command_embedding(command)
        hidden = self.forecast_trunk(torch.cat((encoded_context, command_features), dim=-1))
        shape = (context.shape[0], self.n_channels, self.future_samples)
        residual = (self.mean_head(hidden) + self.command_template(command)).reshape(shape)
        mean = self.phase_forecaster(context) + residual
        raw_log_variance = self.log_variance_head(hidden).reshape(shape)
        interval = self.max_log_variance - self.min_log_variance
        log_variance = self.min_log_variance + interval * torch.sigmoid(raw_log_variance)
        return ForecastDistribution(mean=mean, log_variance=log_variance)

    def decode_response(self, response: Tensor) -> Tensor:
        """Decode command evidence from a response signal and nothing else."""
        self._validate_response(response)
        # Implant amplitude varies substantially with subject anatomy, session,
        # impedance, and reference choice.  Removing only the response's global
        # location and scale makes those nuisances explicit without using any
        # context, command, subject, or split metadata.  Spatial and spectral
        # response structure remains available to the decoder.
        response_mean = response.mean(dim=(-2, -1), keepdim=True)
        response_std = response.std(dim=(-2, -1), unbiased=False, keepdim=True)
        standardized_response = (response - response_mean) / response_std.clamp_min(1e-6)
        features = torch.cat(
            (
                self.response_features(response),
                self.response_features(standardized_response),
            ),
            dim=-1,
        )
        return self.response_decoder(features)

    def forward(
        self,
        context: Tensor,
        command: Tensor,
        observed_future: Tensor | None = None,
    ) -> NeuralTelemetryOutput:
        """Produce a causal forecast and optional future-only observed decode."""
        forecast = self.forecast(context, command)
        forecast_logits = self.decode_response(forecast.mean)
        observed_logits = None if observed_future is None else self.decode_response(observed_future)
        return NeuralTelemetryOutput(
            forecast=forecast,
            forecast_response_logits=forecast_logits,
            observed_response_logits=observed_logits,
        )

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        """Return the number of scalar model parameters."""
        return count_parameters(self, trainable_only=trainable_only)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count scalar parameters, optionally excluding frozen parameters."""
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )
