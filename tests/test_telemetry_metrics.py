"""Numerical and validation tests for telemetry evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from neuro_llm_lab.telemetry.metrics import (
    fit_validation_temperature,
    forecast_metrics,
    gaussian_forecast_metrics,
    latency_metrics,
    multiclass_calibration_metrics,
    reliability_bin_data,
    selective_risk_curve,
    spectral_forecast_metrics,
    subject_cluster_bootstrap_ci,
    temperature_scale_logits,
)


def test_forecast_metrics_known_fixture() -> None:
    observed = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 2.0, 4.0])
    baseline = np.array([2.0, 2.0, 2.0])

    metrics = forecast_metrics(observed, predicted, baseline)

    assert metrics["mae"] == pytest.approx(1.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(1.0 / 3.0))
    assert metrics["r2"] == pytest.approx(0.5)
    assert metrics["pearson_r"] == pytest.approx(np.corrcoef(observed, predicted)[0, 1])
    assert metrics["skill_vs_baseline"] == pytest.approx(0.5)


def test_gaussian_nll_and_interval_coverage() -> None:
    observed = np.array([-1.0, 0.0, 1.0])
    mean = observed.copy()
    standard_deviation = np.ones(3)

    metrics = gaussian_forecast_metrics(observed, mean, standard_deviation)

    assert metrics["gaussian_nll"] == pytest.approx(0.5 * np.log(2.0 * np.pi))
    assert metrics["interval_coverage"] == 1.0
    assert metrics["interval_mean_width"] == pytest.approx(2.0 * 1.6448536269514722)
    assert metrics["interval_level"] == 0.9


def test_multiclass_calibration_and_reliability_bins() -> None:
    labels = np.array([0, 1])
    probabilities = np.array([[0.8, 0.2], [0.4, 0.6]])

    metrics = multiclass_calibration_metrics(labels, probabilities, n_bins=5)
    bins = reliability_bin_data(labels, probabilities, n_bins=5)

    assert metrics["multiclass_nll"] == pytest.approx(-0.5 * (np.log(0.8) + np.log(0.6)))
    assert metrics["brier_score"] == pytest.approx(0.2)
    assert metrics["expected_calibration_error"] == pytest.approx(0.3)
    assert metrics["accuracy"] == 1.0
    assert metrics["mean_confidence"] == pytest.approx(0.7)
    assert bins["count"].sum() == 2
    assert np.allclose(bins["accuracy"][bins["count"] > 0], 1.0)


def test_validation_temperature_reduces_validation_nll() -> None:
    logits = np.array([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [0.0, 3.0]])
    labels = np.array([0, 1, 1, 1])

    temperature = fit_validation_temperature(logits, labels)
    uncalibrated = temperature_scale_logits(logits, 1.0)
    calibrated = temperature_scale_logits(logits, temperature)
    before = multiclass_calibration_metrics(labels, uncalibrated)["multiclass_nll"]
    after = multiclass_calibration_metrics(labels, calibrated)["multiclass_nll"]

    assert temperature > 1.0
    assert after < before
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_subject_cluster_bootstrap_is_deterministic() -> None:
    observed = np.zeros(6)
    predicted = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 3.0])
    subjects = np.repeat(np.arange(3), 2)

    def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))

    first = subject_cluster_bootstrap_ci(
        observed,
        predicted,
        subjects,
        mean_absolute_error,
        n_bootstrap=200,
        seed=42,
    )
    second = subject_cluster_bootstrap_ci(
        observed,
        predicted,
        subjects,
        mean_absolute_error,
        n_bootstrap=200,
        seed=42,
    )

    assert first == second
    assert first["estimate"] == pytest.approx(1.5)
    assert first["ci_lower"] <= first["estimate"] <= first["ci_upper"]
    assert first["confidence_level"] == 0.95


def test_identical_signals_have_perfect_spectral_fidelity() -> None:
    fs = 128.0
    time = np.arange(256) / fs
    signals = np.stack([np.sin(2.0 * np.pi * 10.0 * time), np.cos(2.0 * np.pi * 18.0 * time)])

    metrics = spectral_forecast_metrics(signals, signals.copy(), fs, frequency_band=(1.0, 40.0))

    assert metrics["spectral_fidelity"] == pytest.approx(1.0)
    assert metrics["log_psd_rmse"] == pytest.approx(0.0)
    assert metrics["mean_coherence"] == pytest.approx(1.0)


def test_latency_percentiles_and_sequential_throughput() -> None:
    metrics = latency_metrics(np.array([0.001, 0.002, 0.003]), items_per_call=2)

    assert metrics["latency_mean_ms"] == pytest.approx(2.0)
    assert metrics["latency_p50_ms"] == pytest.approx(2.0)
    assert metrics["latency_p90_ms"] == pytest.approx(2.8)
    assert metrics["latency_p95_ms"] == pytest.approx(2.9)
    assert metrics["latency_p99_ms"] == pytest.approx(2.98)
    assert metrics["throughput_items_per_second"] == pytest.approx(1000.0)


def test_selective_risk_orders_cases_by_confidence() -> None:
    labels = np.array([0, 1, 0])
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])

    curve = selective_risk_curve(labels, probabilities)

    assert np.allclose(curve["coverage"], [1.0 / 3.0, 2.0 / 3.0, 1.0])
    assert np.allclose(curve["risk"], [0.0, 0.5, 1.0 / 3.0])
    assert np.allclose(curve["confidence_threshold"], [0.9, 0.8, 0.6])
    assert curve["aurc"] == pytest.approx(5.0 / 18.0)


@pytest.mark.parametrize(
    ("function", "args", "match"),
    [
        (forecast_metrics, (np.array([]), np.array([])), "must not be empty"),
        (forecast_metrics, (np.ones(2), np.ones(3)), "identical shapes"),
        (
            gaussian_forecast_metrics,
            (np.ones(2), np.ones(2), np.array([1.0, 0.0])),
            "strictly positive",
        ),
        (latency_metrics, (np.array([0.0, 0.1]),), "strictly positive"),
        (
            selective_risk_curve,
            (np.array([0]), np.array([[0.8, 0.3]])),
            "sum to one",
        ),
    ],
)
def test_metrics_fail_clearly_on_invalid_arrays(function, args, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        function(*args)


def test_subject_bootstrap_rejects_single_subject() -> None:
    with pytest.raises(ValueError, match="at least two unique subjects"):
        subject_cluster_bootstrap_ci(
            np.zeros(2),
            np.ones(2),
            np.zeros(2, dtype=int),
            lambda observed, predicted: float(np.mean(predicted - observed)),
            n_bootstrap=5,
        )
