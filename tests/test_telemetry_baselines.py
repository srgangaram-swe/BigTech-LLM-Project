from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from neuro_llm_lab.telemetry.baselines import (
    LogisticResponseDecoder,
    PersistenceForecaster,
    RidgeForecaster,
    TelemetryBaselineSuite,
    fit_telemetry_baselines,
    response_features,
)
from neuro_llm_lab.telemetry.data import TelemetryDataset, simulate_telemetry


@pytest.fixture
def telemetry() -> TelemetryDataset:
    return simulate_telemetry(
        n_trials=72,
        n_channels=4,
        fs=100.0,
        context_seconds=0.4,
        future_seconds=0.5,
        n_subjects=9,
        noise_std=0.2,
        seed=23,
    )


def test_persistence_repeats_last_context_sample_exactly(telemetry: TelemetryDataset) -> None:
    forecast = PersistenceForecaster().fit(telemetry).predict(telemetry)
    test = telemetry.split("test")

    assert forecast.shape == test.future.shape
    np.testing.assert_array_equal(forecast[:, :, 0], test.context[:, :, -1])
    np.testing.assert_array_equal(
        forecast,
        np.repeat(test.context[:, :, -1:], test.n_future_samples, axis=2),
    )


def test_learned_baselines_fit_train_only(telemetry: TelemetryDataset) -> None:
    test_mask = telemetry.splits == "test"
    mutated_context = telemetry.context.copy()
    mutated_future = telemetry.future.copy()
    mutated_context[test_mask] += np.float32(20.0)
    mutated_future[test_mask] *= np.float32(-15.0)
    mutated = replace(telemetry, context=mutated_context, future=mutated_future)

    original_fit = fit_telemetry_baselines(telemetry, random_state=5)
    mutated_fit = fit_telemetry_baselines(mutated, random_state=5)
    original_evidence = original_fit.predict(telemetry)
    mutated_fit_evidence = mutated_fit.predict(telemetry)

    np.testing.assert_array_equal(
        original_evidence.command_mean_forecast,
        mutated_fit_evidence.command_mean_forecast,
    )
    np.testing.assert_allclose(
        original_evidence.ridge_forecast,
        mutated_fit_evidence.ridge_forecast,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        original_evidence.response_probability,
        mutated_fit_evidence.response_probability,
        rtol=0.0,
        atol=0.0,
    )


def test_suite_returns_finite_typed_metric_evidence(telemetry: TelemetryDataset) -> None:
    suite = TelemetryBaselineSuite(context_points=6, random_state=11).fit(telemetry)
    evidence = suite.predict(telemetry, "test")
    values = evidence.as_dict()
    n_test = telemetry.split("test").n_trials

    assert evidence.observed_future.shape == (n_test, 4, 50)
    assert evidence.persistence_forecast.shape == evidence.observed_future.shape
    assert evidence.command_mean_forecast.shape == evidence.observed_future.shape
    assert evidence.ridge_forecast.shape == evidence.observed_future.shape
    assert evidence.response_probability.shape == (n_test, 4)
    assert evidence.response_prediction.shape == evidence.command.shape == (n_test,)
    assert all(isinstance(value, np.ndarray) for value in values.values())
    assert all(np.isfinite(value).all() for value in values.values())
    assert evidence.ridge_forecast.dtype == np.float32
    assert evidence.response_probability.dtype == np.float32
    assert evidence.response_prediction.dtype == np.int64
    np.testing.assert_allclose(evidence.response_probability.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(
        evidence.response_prediction,
        evidence.response_probability.argmax(axis=1),
    )
    assert len(suite.response_decoder.feature_names) == 4 * 10
    assert "CTX00.mean" in suite.response_decoder.feature_names
    assert "CTX03.beta_log_power" in suite.response_decoder.feature_names


def test_response_decoder_beats_chance_on_easy_deterministic_simulation() -> None:
    easy = simulate_telemetry(
        n_trials=240,
        n_channels=6,
        fs=100.0,
        context_seconds=0.5,
        future_seconds=1.0,
        n_subjects=12,
        noise_std=0.05,
        seed=101,
    )
    decoder = LogisticResponseDecoder(c=2.0, random_state=7).fit(easy)
    prediction = decoder.predict(easy, "test")
    truth = easy.split("test").command

    accuracy = float(np.mean(prediction == truth))
    assert accuracy > 1.0 / len(easy.command_names) + 0.20


def test_baselines_validate_fit_state_parameters_and_dataset_contract(
    telemetry: TelemetryDataset,
) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        RidgeForecaster().predict(telemetry)
    with pytest.raises(ValueError, match="alpha"):
        RidgeForecaster(alpha=0.0)
    with pytest.raises(ValueError, match="context_points"):
        RidgeForecaster(context_points=0)

    fitted = PersistenceForecaster().fit(telemetry)
    incompatible = simulate_telemetry(
        n_trials=36,
        n_channels=5,
        fs=100.0,
        context_seconds=0.4,
        future_seconds=0.5,
        n_subjects=6,
        seed=8,
    )
    with pytest.raises(ValueError, match="differ from the fitted dataset"):
        fitted.predict(incompatible)
    with pytest.raises(ValueError, match="split must be one of"):
        fitted.predict(telemetry, "holdout")

    with pytest.raises(TypeError, match="float32"):
        response_features(telemetry.future.astype(np.float64), fs=telemetry.fs)
