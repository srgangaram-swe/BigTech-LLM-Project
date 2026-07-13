"""Metrics for simulated cortical telemetry forecasting and command decoding.

The functions in this module are deliberately NumPy-first so evaluation can be
run independently of a training framework.  Inputs are validated aggressively:
silent broadcasting, empty arrays, and non-finite values would make benchmark
results difficult to audit and therefore raise clear exceptions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.signal import coherence, welch
from scipy.special import logsumexp

FloatArray: TypeAlias = NDArray[np.float64]
MetricFunction: TypeAlias = Callable[[FloatArray, FloatArray], float]


def _numeric_array(values: ArrayLike, name: str, *, ndim: int | None = None) -> FloatArray:
    """Return a finite, non-empty float array with an optional dimensionality."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric array") from exc
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _paired_arrays(
    observed: ArrayLike,
    predicted: ArrayLike,
    observed_name: str = "observed",
    predicted_name: str = "predicted",
) -> tuple[FloatArray, FloatArray]:
    observed_array = _numeric_array(observed, observed_name)
    predicted_array = _numeric_array(predicted, predicted_name)
    if observed_array.shape != predicted_array.shape:
        raise ValueError(
            f"{observed_name} and {predicted_name} must have identical shapes; "
            f"got {observed_array.shape} and {predicted_array.shape}"
        )
    return observed_array, predicted_array


def _labels_and_probabilities(
    labels: ArrayLike, probabilities: ArrayLike
) -> tuple[NDArray[np.int64], FloatArray]:
    raw_labels = np.asarray(labels)
    if raw_labels.ndim != 1 or raw_labels.size == 0:
        raise ValueError("labels must be a non-empty 1D array")
    if not np.issubdtype(raw_labels.dtype, np.integer) and (
        not np.issubdtype(raw_labels.dtype, np.number)
        or not np.all(np.equal(raw_labels, np.floor(raw_labels)))
    ):
        raise TypeError("labels must contain integer class indices")
    label_array = raw_labels.astype(np.int64, copy=False)
    probability_array = _numeric_array(probabilities, "probabilities", ndim=2)
    if probability_array.shape[0] != label_array.size:
        raise ValueError("labels length must match the number of probability rows")
    if probability_array.shape[1] < 2:
        raise ValueError("probabilities must contain at least two classes")
    if np.any(probability_array < 0.0) or np.any(probability_array > 1.0):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(probability_array.sum(axis=1), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("each probability row must sum to one")
    if np.any(label_array < 0) or np.any(label_array >= probability_array.shape[1]):
        raise ValueError("labels contain a class index outside the probability columns")
    return label_array, probability_array


def forecast_metrics(
    observed: ArrayLike,
    predicted: ArrayLike,
    baseline_prediction: ArrayLike | None = None,
) -> dict[str, float]:
    """Compute deterministic forecast error, association, and baseline skill.

    R-squared uses the observed sample mean as its reference.  Forecast skill is
    ``1 - model MSE / baseline MSE``; positive values improve on the baseline.
    If no baseline is supplied, the observed climatological mean is used.  R²,
    correlation, or skill are reported as NaN when their denominator is exactly
    zero rather than inventing a finite result for an undefined statistic.
    """
    observed_array, predicted_array = _paired_arrays(observed, predicted)
    error = predicted_array - observed_array
    mse = float(np.mean(np.square(error)))
    mae = float(np.mean(np.abs(error)))

    centered_observed = observed_array - np.mean(observed_array)
    sum_squares = float(np.sum(np.square(centered_observed)))
    r_squared = float(1.0 - np.sum(np.square(error)) / sum_squares) if sum_squares > 0 else np.nan

    observed_flat = observed_array.ravel()
    predicted_flat = predicted_array.ravel()
    if np.std(observed_flat) > 0 and np.std(predicted_flat) > 0:
        pearson_r = float(np.corrcoef(observed_flat, predicted_flat)[0, 1])
    else:
        pearson_r = np.nan

    if baseline_prediction is None:
        baseline_array = np.full_like(observed_array, np.mean(observed_array))
    else:
        _, baseline_array = _paired_arrays(
            observed_array, baseline_prediction, "observed", "baseline_prediction"
        )
    baseline_mse = float(np.mean(np.square(baseline_array - observed_array)))
    skill = float(1.0 - mse / baseline_mse) if baseline_mse > 0 else np.nan
    return {
        "mae": mae,
        "rmse": float(np.sqrt(mse)),
        "r2": r_squared,
        "pearson_r": pearson_r,
        "skill_vs_baseline": skill,
    }


def gaussian_forecast_metrics(
    observed: ArrayLike,
    mean: ArrayLike,
    standard_deviation: ArrayLike,
    *,
    interval_level: float = 0.90,
) -> dict[str, float]:
    """Evaluate a factorized Gaussian forecast and its central interval.

    The Gaussian negative log likelihood is averaged over every scalar target.
    ``interval_coverage`` is the empirical coverage of the requested two-sided
    central interval; the default is the conventional 90% interval.
    """
    observed_array, mean_array = _paired_arrays(observed, mean, "observed", "mean")
    std_array = _numeric_array(standard_deviation, "standard_deviation")
    if std_array.shape != observed_array.shape:
        raise ValueError(
            "standard_deviation must have the same shape as observed; "
            f"got {std_array.shape} and {observed_array.shape}"
        )
    if np.any(std_array <= 0):
        raise ValueError("standard_deviation must be strictly positive")
    if not np.isfinite(interval_level) or not 0.0 < interval_level < 1.0:
        raise ValueError("interval_level must lie strictly between zero and one")

    variance = np.square(std_array)
    squared_error = np.square(observed_array - mean_array)
    nll = 0.5 * (np.log(2.0 * np.pi * variance) + squared_error / variance)

    # scipy.stats.norm.ppf without importing the larger stats namespace.
    from scipy.special import ndtri

    z_score = float(ndtri(0.5 + interval_level / 2.0))
    lower = mean_array - z_score * std_array
    upper = mean_array + z_score * std_array
    coverage = np.mean((observed_array >= lower) & (observed_array <= upper))
    return {
        "gaussian_nll": float(np.mean(nll)),
        "interval_coverage": float(coverage),
        "interval_mean_width": float(np.mean(upper - lower)),
        "interval_level": float(interval_level),
    }


def reliability_bin_data(
    labels: ArrayLike,
    probabilities: ArrayLike,
    *,
    n_bins: int = 10,
) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Aggregate top-label confidence and accuracy for a reliability diagram."""
    label_array, probability_array = _labels_and_probabilities(labels, probabilities)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    prediction = np.argmax(probability_array, axis=1)
    confidence = np.max(probability_array, axis=1)
    correct = prediction == label_array
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    assignments = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    counts = np.bincount(assignments, minlength=n_bins).astype(np.int64, copy=False)
    mean_confidence = np.full(n_bins, np.nan, dtype=np.float64)
    accuracy = np.full(n_bins, np.nan, dtype=np.float64)
    for bin_index in range(n_bins):
        selected = assignments == bin_index
        if np.any(selected):
            mean_confidence[bin_index] = float(np.mean(confidence[selected]))
            accuracy[bin_index] = float(np.mean(correct[selected]))
    return {
        "bin_lower": edges[:-1],
        "bin_upper": edges[1:],
        "count": counts,
        "mean_confidence": mean_confidence,
        "accuracy": accuracy,
        "calibration_gap": accuracy - mean_confidence,
    }


def multiclass_calibration_metrics(
    labels: ArrayLike,
    probabilities: ArrayLike,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Return multiclass NLL, Brier score, top-label ECE, and accuracy.

    The multiclass Brier score is the mean sum of squared class-probability
    errors per observation (it is not divided by the number of classes).
    Expected calibration error uses absolute top-label gaps weighted by bin
    occupancy.
    """
    label_array, probability_array = _labels_and_probabilities(labels, probabilities)
    bins = reliability_bin_data(label_array, probability_array, n_bins=n_bins)
    row_indices = np.arange(label_array.size)
    selected_probability = probability_array[row_indices, label_array]
    tiny = np.finfo(np.float64).tiny
    nll = -np.mean(np.log(np.clip(selected_probability, tiny, 1.0)))
    one_hot = np.eye(probability_array.shape[1], dtype=np.float64)[label_array]
    brier = np.mean(np.sum(np.square(probability_array - one_hot), axis=1))
    counts = bins["count"].astype(np.float64)
    gaps = bins["calibration_gap"]
    populated = counts > 0
    ece = np.sum((counts[populated] / label_array.size) * np.abs(gaps[populated]))
    confidence = np.max(probability_array, axis=1)
    predictions = np.argmax(probability_array, axis=1)
    return {
        "multiclass_nll": float(nll),
        "brier_score": float(brier),
        "expected_calibration_error": float(ece),
        "accuracy": float(np.mean(predictions == label_array)),
        "mean_confidence": float(np.mean(confidence)),
    }


def temperature_scale_logits(logits: ArrayLike, temperature: float) -> FloatArray:
    """Convert logits to probabilities using one positive scalar temperature."""
    logits_array = _numeric_array(logits, "logits", ndim=2)
    if logits_array.shape[1] < 2:
        raise ValueError("logits must contain at least two classes")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and strictly positive")
    scaled = logits_array / float(temperature)
    log_probabilities = scaled - logsumexp(scaled, axis=1, keepdims=True)
    return np.exp(log_probabilities)


def fit_validation_temperature(
    validation_logits: ArrayLike,
    validation_labels: ArrayLike,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit a scalar temperature using validation data only.

    Callers should never pass test labels: the fitted scalar is a learned
    calibration parameter.  Optimization is performed in log-temperature space
    for positivity and improved numerical conditioning.
    """
    logits_array = _numeric_array(validation_logits, "validation_logits", ndim=2)
    if logits_array.shape[1] < 2:
        raise ValueError("validation_logits must contain at least two classes")
    raw_labels = np.asarray(validation_labels)
    if raw_labels.ndim != 1 or raw_labels.size == 0:
        raise ValueError("validation_labels must be a non-empty 1D array")
    if raw_labels.shape[0] != logits_array.shape[0]:
        raise ValueError("validation_labels length must match validation_logits rows")
    if not np.issubdtype(raw_labels.dtype, np.integer):
        raise TypeError("validation_labels must contain integer class indices")
    labels = raw_labels.astype(np.int64, copy=False)
    if np.any(labels < 0) or np.any(labels >= logits_array.shape[1]):
        raise ValueError("validation_labels contain an index outside the logits columns")
    if len(bounds) != 2 or not all(np.isfinite(value) and value > 0 for value in bounds):
        raise ValueError("bounds must contain two finite, positive temperatures")
    lower, upper = map(float, bounds)
    if lower >= upper:
        raise ValueError("temperature bounds must be strictly increasing")

    row_indices = np.arange(labels.size)

    def mean_nll(log_temperature: float) -> float:
        scaled = logits_array / np.exp(log_temperature)
        log_normalizer = logsumexp(scaled, axis=1)
        return float(np.mean(log_normalizer - scaled[row_indices, labels]))

    result = minimize_scalar(
        mean_nll,
        bounds=(float(np.log(lower)), float(np.log(upper))),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"temperature optimization failed: {result.message}")
    return float(np.exp(result.x))


def subject_cluster_bootstrap_ci(
    observed: ArrayLike,
    predicted: ArrayLike,
    subject_ids: ArrayLike,
    metric: MetricFunction,
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile CI from resampling subjects, retaining within-subject trials.

    Subjects, rather than individual trials or samples, are sampled with
    replacement.  This preserves the dependence structure expected in repeated
    neural telemetry and avoids falsely narrow trial-level intervals.
    """
    observed_array, predicted_array = _paired_arrays(observed, predicted)
    if observed_array.shape[0] < 1:
        raise ValueError("observed must contain at least one row")
    subject_array = np.asarray(subject_ids)
    if subject_array.ndim != 1 or subject_array.size == 0:
        raise ValueError("subject_ids must be a non-empty 1D array")
    if subject_array.shape[0] != observed_array.shape[0]:
        raise ValueError("subject_ids length must match the first dimension of observed")
    if subject_array.dtype.kind in {"f", "c"} and not np.isfinite(subject_array).all():
        raise ValueError("subject_ids must contain only finite values")
    if not callable(metric):
        raise TypeError("metric must be callable")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 1
    ):
        raise ValueError("n_bootstrap must be a positive integer")
    if not np.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    subjects = np.unique(subject_array)
    if subjects.size < 2:
        raise ValueError("subject-cluster bootstrap requires at least two unique subjects")
    indices_by_subject = [np.flatnonzero(subject_array == subject) for subject in subjects]
    estimate = float(metric(observed_array, predicted_array))
    if not np.isfinite(estimate):
        raise ValueError("metric returned a non-finite point estimate")

    rng = np.random.default_rng(int(seed))
    bootstrap_estimates = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sampled_subjects = rng.integers(0, subjects.size, size=subjects.size)
        sampled_indices = np.concatenate([indices_by_subject[item] for item in sampled_subjects])
        value = float(metric(observed_array[sampled_indices], predicted_array[sampled_indices]))
        if not np.isfinite(value):
            raise ValueError("metric returned a non-finite bootstrap estimate")
        bootstrap_estimates[index] = value

    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(bootstrap_estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": estimate,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": float(confidence_level),
        "n_bootstrap": float(n_bootstrap),
    }


def subject_cluster_bootstrap_cis(
    observed: ArrayLike,
    predicted: ArrayLike,
    subject_ids: ArrayLike,
    metrics: Mapping[str, MetricFunction],
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compute deterministic subject-cluster intervals for named metrics."""
    if not metrics:
        raise ValueError("metrics must contain at least one named metric")
    results: dict[str, dict[str, float]] = {}
    for offset, (name, metric) in enumerate(metrics.items()):
        if not isinstance(name, str) or not name:
            raise ValueError("metric names must be non-empty strings")
        results[name] = subject_cluster_bootstrap_ci(
            observed,
            predicted,
            subject_ids,
            metric,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=int(seed) + offset,
        )
    return results


def spectral_forecast_metrics(
    observed: ArrayLike,
    predicted: ArrayLike,
    fs: float,
    *,
    frequency_band: tuple[float, float] | None = None,
    nperseg: int | None = None,
) -> dict[str, float]:
    """Compare spectral power and magnitude-squared coherence.

    Spectral fidelity is one minus the normalized L1 PSD distance and therefore
    lies in [0, 1].  Welch spectra and coherence are computed per trace along
    the final dimension, then averaged across all leading dimensions.
    """
    observed_array, predicted_array = _paired_arrays(observed, predicted)
    if observed_array.ndim < 1 or observed_array.shape[-1] < 4:
        raise ValueError("signals must contain at least four samples on the final axis")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and strictly positive")
    samples = observed_array.shape[-1]
    if nperseg is None:
        # Prefer multiple Welch segments so coherence is not trivially one from
        # a single periodogram (except for the irreducible four-sample case).
        segment_length = min(256, max(4, samples // 2))
    elif isinstance(nperseg, bool) or not isinstance(nperseg, (int, np.integer)):
        raise TypeError("nperseg must be an integer or None")
    elif nperseg < 4 or nperseg > samples:
        raise ValueError("nperseg must be between four and the signal length")
    else:
        segment_length = int(nperseg)

    if frequency_band is None:
        lower_frequency, upper_frequency = 0.0, fs / 2.0
    else:
        if len(frequency_band) != 2 or not all(np.isfinite(value) for value in frequency_band):
            raise ValueError("frequency_band must contain two finite values")
        lower_frequency, upper_frequency = map(float, frequency_band)
        if lower_frequency < 0 or lower_frequency >= upper_frequency or upper_frequency > fs / 2:
            raise ValueError("frequency_band must satisfy 0 <= low < high <= Nyquist")

    observed_traces = observed_array.reshape(-1, samples)
    predicted_traces = predicted_array.reshape(-1, samples)
    frequencies, observed_psd = welch(
        observed_traces, fs=fs, nperseg=segment_length, axis=-1, scaling="density"
    )
    _, predicted_psd = welch(
        predicted_traces, fs=fs, nperseg=segment_length, axis=-1, scaling="density"
    )
    selected = (frequencies >= lower_frequency) & (frequencies <= upper_frequency)
    if not np.any(selected):
        raise ValueError("frequency_band does not contain a Welch frequency bin")
    observed_band = observed_psd[:, selected]
    predicted_band = predicted_psd[:, selected]
    denominator = np.sum(observed_band + predicted_band, axis=1)
    psd_distance = np.sum(np.abs(observed_band - predicted_band), axis=1)
    fidelity = np.where(denominator > 0, 1.0 - psd_distance / denominator, 1.0)
    tiny = np.finfo(np.float64).tiny
    log_psd_rmse = np.sqrt(
        np.mean(
            np.square(np.log(observed_band + tiny) - np.log(predicted_band + tiny)),
            axis=1,
        )
    )

    coherence_values = []
    for observed_trace, predicted_trace in zip(observed_traces, predicted_traces, strict=True):
        coherence_frequencies, trace_coherence = coherence(
            observed_trace, predicted_trace, fs=fs, nperseg=segment_length
        )
        coherence_selected = (coherence_frequencies >= lower_frequency) & (
            coherence_frequencies <= upper_frequency
        )
        coherence_values.append(float(np.mean(trace_coherence[coherence_selected])))
    mean_coherence = float(np.mean(coherence_values))
    return {
        "spectral_fidelity": float(np.clip(np.mean(fidelity), 0.0, 1.0)),
        "log_psd_rmse": float(np.mean(log_psd_rmse)),
        "mean_coherence": float(np.clip(mean_coherence, 0.0, 1.0)),
    }


def latency_metrics(
    latencies_seconds: ArrayLike,
    *,
    items_per_call: int = 1,
) -> dict[str, float]:
    """Summarize sequential inference latency and effective throughput."""
    latencies = _numeric_array(latencies_seconds, "latencies_seconds", ndim=1)
    if np.any(latencies <= 0):
        raise ValueError("latencies_seconds must be strictly positive")
    if (
        isinstance(items_per_call, bool)
        or not isinstance(items_per_call, (int, np.integer))
        or items_per_call < 1
    ):
        raise ValueError("items_per_call must be a positive integer")
    milliseconds = latencies * 1000.0
    return {
        "latency_mean_ms": float(np.mean(milliseconds)),
        "latency_p50_ms": float(np.percentile(milliseconds, 50)),
        "latency_p90_ms": float(np.percentile(milliseconds, 90)),
        "latency_p95_ms": float(np.percentile(milliseconds, 95)),
        "latency_p99_ms": float(np.percentile(milliseconds, 99)),
        "throughput_items_per_second": float(
            latencies.size * int(items_per_call) / np.sum(latencies)
        ),
    }


def selective_risk_curve(
    labels: ArrayLike,
    probabilities: ArrayLike,
) -> dict[str, FloatArray | float]:
    """Return top-label error risk as progressively less confident cases enter.

    Rows are sorted by descending maximum class probability.  Each point reports
    the coverage, empirical classification error among accepted rows, and the
    lowest confidence admitted at that point.  Lower area under the risk-
    coverage curve (AURC) is better.
    """
    label_array, probability_array = _labels_and_probabilities(labels, probabilities)
    predictions = np.argmax(probability_array, axis=1)
    confidence = np.max(probability_array, axis=1)
    order = np.argsort(-confidence, kind="stable")
    sorted_errors = (predictions[order] != label_array[order]).astype(np.float64)
    count = np.arange(1, label_array.size + 1, dtype=np.float64)
    coverage = count / label_array.size
    risk = np.cumsum(sorted_errors) / count
    thresholds = confidence[order]
    return {
        "coverage": coverage,
        "risk": risk,
        "confidence_threshold": thresholds,
        "aurc": float(np.mean(risk)),
    }
