from __future__ import annotations

import numpy as np
import pytest
import torch

from neuro_llm_lab.telemetry.data import simulate_telemetry
from neuro_llm_lab.telemetry.model import NeuralTelemetryCodec
from neuro_llm_lab.telemetry.training import TelemetryTrainer, TelemetryTrainerConfig


@pytest.fixture
def codec() -> NeuralTelemetryCodec:
    torch.manual_seed(3)
    return NeuralTelemetryCodec(
        n_channels=4,
        n_commands=4,
        context_samples=24,
        future_samples=30,
        hidden_dim=16,
    )


def test_codec_shapes_and_positive_bounded_uncertainty(
    codec: NeuralTelemetryCodec,
) -> None:
    context = torch.randn(5, 4, 24)
    future = torch.randn(5, 4, 30)
    command = torch.tensor([0, 1, 2, 3, 1])

    output = codec(context, command, observed_future=future)

    assert output.forecast_mean.shape == output.forecast_log_variance.shape == (5, 4, 30)
    assert output.forecast_variance.shape == (5, 4, 30)
    assert output.response_logits is not None
    assert output.response_logits.shape == output.round_trip_logits.shape == (5, 4)
    assert torch.isfinite(output.forecast_variance).all()
    assert torch.all(output.forecast_variance > 0)
    assert torch.all(output.forecast_log_variance >= codec.min_log_variance)
    assert torch.all(output.forecast_log_variance <= codec.max_log_variance)
    assert codec.count_parameters() > 0


def test_forecast_changes_with_command_for_identical_past(
    codec: NeuralTelemetryCodec,
) -> None:
    context = torch.randn(1, 4, 24).repeat(4, 1, 1)
    command = torch.arange(4)

    forecast = codec.forecast(context, command).mean

    assert not torch.allclose(forecast[0], forecast[1])
    assert torch.unique(forecast.reshape(4, -1), dim=0).shape[0] == 4


def test_observed_response_decoder_is_independent_of_context_and_command(
    codec: NeuralTelemetryCodec,
) -> None:
    response = torch.randn(3, 4, 30)
    first = codec(torch.randn(3, 4, 24), torch.tensor([0, 1, 2]), response)
    second = codec(torch.randn(3, 4, 24), torch.tensor([3, 3, 3]), response)

    assert first.response_logits is not None and second.response_logits is not None
    torch.testing.assert_close(first.response_logits, second.response_logits)
    torch.testing.assert_close(first.response_logits, codec.decode_response(response))
    # Global acquisition offset/gain are response-only nuisance variables.
    transformed = codec.decode_response(3.0 * response + 4.0)
    assert transformed.shape == first.response_logits.shape
    assert torch.isfinite(transformed).all()


def test_tiny_training_is_finite_and_prediction_shapes() -> None:
    data = simulate_telemetry(
        n_trials=36,
        n_channels=4,
        fs=100.0,
        context_seconds=0.24,
        future_seconds=0.3,
        n_subjects=6,
        seed=9,
    )
    torch.manual_seed(9)
    model = NeuralTelemetryCodec(4, 4, 24, 30, hidden_dim=12)
    trainer = TelemetryTrainer(
        model,
        TelemetryTrainerConfig(
            epochs=2,
            batch_size=12,
            learning_rate=2e-3,
            early_stopping_patience=2,
            seed=9,
        ),
    )

    result = trainer.fit(data)
    evidence = trainer.predict(data, "test")
    metrics = trainer.evaluate(data, "test")
    n_test = data.split("test").n_trials

    assert len(result.history) == 2
    assert all(np.isfinite(epoch["train_loss"]) for epoch in result.history)
    assert result.history[-1]["train_loss"] <= result.history[0]["train_loss"]
    assert np.isfinite(result.best_validation_loss)
    assert evidence["forecast_mean"].shape == (n_test, 4, 30)
    assert evidence["forecast_variance"].shape == (n_test, 4, 30)
    assert evidence["response_probability"].shape == (n_test, 4)
    assert evidence["round_trip_probability"].shape == (n_test, 4)
    assert evidence["command"].shape == (n_test,)
    assert np.all(np.isfinite(evidence["forecast_mean"]))
    assert np.all(evidence["forecast_variance"] > 0)
    assert all(np.isfinite(value) for value in metrics.values())
