"""Accessible, headless figures for simulated cortical telemetry experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from numpy.typing import ArrayLike, NDArray  # noqa: E402
from scipy.signal import welch  # noqa: E402

_DPI = 150
_COLORS = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
)
_GRID_COLOR = "#D8DEE9"


def _save(fig: Any, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _style_axis(axis: Any) -> None:
    axis.grid(True, color=_GRID_COLOR, linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _finite_array(values: ArrayLike, name: str, *, ndim: int | None = None) -> NDArray[np.float64]:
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


def _matching_1d(**arrays: ArrayLike) -> dict[str, NDArray[np.float64]]:
    converted = {name: _finite_array(value, name, ndim=1) for name, value in arrays.items()}
    lengths = {array.size for array in converted.values()}
    if len(lengths) != 1:
        shapes = ", ".join(f"{name}={array.shape}" for name, array in converted.items())
        raise ValueError(f"arrays must have matching lengths; got {shapes}")
    return converted


def plot_learning_curves(
    history: Mapping[str, ArrayLike],
    path: str | Path,
    *,
    epochs: ArrayLike | None = None,
    title: str = "Simulated telemetry model learning curves",
    y_label: str = "metric value",
) -> Path:
    """Plot any set of equally sized train/validation learning curves."""
    if not history:
        raise ValueError("history must contain at least one curve")
    curves: dict[str, NDArray[np.float64]] = {}
    for name, values in history.items():
        if not isinstance(name, str) or not name:
            raise ValueError("history keys must be non-empty strings")
        curves[name] = _finite_array(values, f"history[{name!r}]", ndim=1)
    lengths = {curve.size for curve in curves.values()}
    if len(lengths) != 1:
        raise ValueError("all learning curves must have the same number of epochs")
    n_epochs = next(iter(lengths))
    epoch_values = (
        np.arange(1, n_epochs + 1, dtype=np.float64)
        if epochs is None
        else _finite_array(epochs, "epochs", ndim=1)
    )
    if epoch_values.size != n_epochs:
        raise ValueError("epochs length must match every learning curve")
    if np.any(np.diff(epoch_values) <= 0):
        raise ValueError("epochs must be strictly increasing")

    fig, axis = plt.subplots(figsize=(8.2, 4.7), constrained_layout=True)
    for index, (name, curve) in enumerate(curves.items()):
        is_validation = "val" in name.lower() or "test" in name.lower()
        axis.plot(
            epoch_values,
            curve,
            color=_COLORS[index % len(_COLORS)],
            linestyle="--" if is_validation else "-",
            marker="o" if n_epochs <= 20 else None,
            markersize=3.5,
            linewidth=1.8,
            label=name.replace("_", " "),
        )
    axis.set(xlabel="epoch", ylabel=y_label, title=title)
    axis.legend(frameon=False, ncols=min(3, len(curves)))
    _style_axis(axis)
    return _save(fig, path)


def plot_forecast_fan(
    time_seconds: ArrayLike,
    observed: ArrayLike,
    forecast_mean: ArrayLike,
    forecast_std: ArrayLike,
    path: str | Path,
    *,
    title: str = "Forecast of simulated cortical field-potential",
    channel_name: str | None = None,
) -> Path:
    """Plot a Gaussian forecast mean with central 50% and 90% intervals."""
    arrays = _matching_1d(
        time_seconds=time_seconds,
        observed=observed,
        forecast_mean=forecast_mean,
        forecast_std=forecast_std,
    )
    if np.any(arrays["forecast_std"] <= 0):
        raise ValueError("forecast_std must be strictly positive")
    if np.any(np.diff(arrays["time_seconds"]) <= 0):
        raise ValueError("time_seconds must be strictly increasing")

    time = arrays["time_seconds"]
    mean = arrays["forecast_mean"]
    std = arrays["forecast_std"]
    fig, axis = plt.subplots(figsize=(9.2, 4.4), constrained_layout=True)
    axis.fill_between(
        time,
        mean - 1.6448536269514722 * std,
        mean + 1.6448536269514722 * std,
        color=_COLORS[0],
        alpha=0.16,
        linewidth=0,
        label="90% predictive interval",
    )
    axis.fill_between(
        time,
        mean - 0.6744897501960817 * std,
        mean + 0.6744897501960817 * std,
        color=_COLORS[0],
        alpha=0.32,
        linewidth=0,
        label="50% predictive interval",
    )
    axis.plot(time, arrays["observed"], color="#222222", linewidth=1.25, label="observed")
    axis.plot(time, mean, color=_COLORS[0], linewidth=1.7, label="forecast mean")
    label = "amplitude (a.u.)" if channel_name is None else f"{channel_name} amplitude (a.u.)"
    axis.set(xlabel="time after command (s)", ylabel=label, title=title)
    axis.legend(frameon=False, ncols=2)
    _style_axis(axis)
    return _save(fig, path)


def plot_forecast_psd(
    observed: ArrayLike,
    predicted: ArrayLike,
    fs: float,
    path: str | Path,
    *,
    max_frequency: float | None = None,
    title: str = "Spectral fidelity of simulated cortical field-potential forecasts",
) -> Path:
    """Plot mean observed and predicted Welch power spectral densities."""
    observed_array = _finite_array(observed, "observed")
    predicted_array = _finite_array(predicted, "predicted")
    if observed_array.shape != predicted_array.shape:
        raise ValueError("observed and predicted must have identical shapes")
    if observed_array.ndim < 1 or observed_array.shape[-1] < 4:
        raise ValueError("signals must have at least four samples on the final axis")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and strictly positive")
    if max_frequency is None:
        max_frequency = fs / 2.0
    if not np.isfinite(max_frequency) or not 0 < max_frequency <= fs / 2.0:
        raise ValueError("max_frequency must lie in (0, Nyquist]")

    nperseg = min(256, observed_array.shape[-1])
    frequencies, observed_psd = welch(observed_array, fs=fs, nperseg=nperseg, axis=-1)
    _, predicted_psd = welch(predicted_array, fs=fs, nperseg=nperseg, axis=-1)
    observed_mean = observed_psd.reshape(-1, observed_psd.shape[-1]).mean(axis=0)
    predicted_mean = predicted_psd.reshape(-1, predicted_psd.shape[-1]).mean(axis=0)
    selected = frequencies <= max_frequency
    tiny = np.finfo(np.float64).tiny
    fig, axis = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    axis.semilogy(
        frequencies[selected],
        np.maximum(observed_mean[selected], tiny),
        color="#222222",
        linewidth=1.7,
        label="observed",
    )
    axis.semilogy(
        frequencies[selected],
        np.maximum(predicted_mean[selected], tiny),
        color=_COLORS[1],
        linewidth=1.7,
        linestyle="--",
        label="predicted",
    )
    axis.set(xlabel="frequency (Hz)", ylabel="power spectral density", title=title)
    axis.legend(frameon=False)
    _style_axis(axis)
    return _save(fig, path)


def plot_reliability_diagram(
    bin_data: Mapping[str, ArrayLike],
    path: str | Path,
    *,
    title: str = "Command-decoder reliability on simulated telemetry",
) -> Path:
    """Plot populated top-label reliability bins and sample counts."""
    required = ("bin_lower", "bin_upper", "count", "mean_confidence", "accuracy")
    missing = [name for name in required if name not in bin_data]
    if missing:
        raise ValueError(f"bin_data is missing required keys: {missing}")
    lower = np.asarray(bin_data["bin_lower"], dtype=np.float64)
    upper = np.asarray(bin_data["bin_upper"], dtype=np.float64)
    counts = np.asarray(bin_data["count"], dtype=np.float64)
    confidence = np.asarray(bin_data["mean_confidence"], dtype=np.float64)
    accuracy = np.asarray(bin_data["accuracy"], dtype=np.float64)
    if any(
        array.ndim != 1 or array.size == 0 for array in (lower, upper, counts, confidence, accuracy)
    ):
        raise ValueError("reliability arrays must be non-empty and one-dimensional")
    if len({array.size for array in (lower, upper, counts, confidence, accuracy)}) != 1:
        raise ValueError("reliability arrays must have matching lengths")
    if (
        not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or not np.isfinite(counts).all()
    ):
        raise ValueError("reliability bin edges and counts must be finite")
    if np.any(counts < 0) or np.any(upper <= lower):
        raise ValueError("reliability counts must be non-negative and bin widths positive")
    populated = counts > 0
    if not np.any(populated):
        raise ValueError("reliability data must contain at least one populated bin")
    if not np.isfinite(confidence[populated]).all() or not np.isfinite(accuracy[populated]).all():
        raise ValueError("populated reliability bins must have finite confidence and accuracy")

    fig, (main_axis, count_axis) = plt.subplots(
        2,
        1,
        figsize=(6.6, 6.6),
        gridspec_kw={"height_ratios": [4, 1]},
        sharex=True,
        constrained_layout=True,
    )
    main_axis.plot([0, 1], [0, 1], color="#555555", linestyle=":", label="perfect calibration")
    main_axis.plot(
        confidence[populated],
        accuracy[populated],
        color=_COLORS[0],
        marker="o",
        linewidth=1.8,
        label="decoder",
    )
    main_axis.set(ylabel="empirical accuracy", title=title, xlim=(0, 1), ylim=(0, 1))
    main_axis.legend(frameon=False)
    _style_axis(main_axis)
    centers = (lower + upper) / 2.0
    count_axis.bar(
        centers,
        counts,
        width=0.9 * (upper - lower),
        color=_COLORS[0],
        alpha=0.75,
    )
    count_axis.set(xlabel="mean predicted confidence", ylabel="count", xlim=(0, 1))
    _style_axis(count_axis)
    return _save(fig, path)


def plot_selective_risk(
    curve: Mapping[str, ArrayLike],
    path: str | Path,
    *,
    title: str = "Selective command-decoding risk on simulated telemetry",
) -> Path:
    """Plot empirical error risk against retained-case coverage."""
    if "coverage" not in curve or "risk" not in curve:
        raise ValueError("curve must contain coverage and risk")
    arrays = _matching_1d(coverage=curve["coverage"], risk=curve["risk"])
    coverage = arrays["coverage"]
    risk = arrays["risk"]
    if np.any((coverage <= 0) | (coverage > 1)) or np.any(np.diff(coverage) < 0):
        raise ValueError("coverage must be non-decreasing and lie in (0, 1]")
    if np.any((risk < 0) | (risk > 1)):
        raise ValueError("risk must lie in [0, 1]")

    fig, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    axis.plot(coverage, risk, color=_COLORS[1], linewidth=2.0)
    axis.fill_between(coverage, 0, risk, color=_COLORS[1], alpha=0.13)
    axis.set(
        xlabel="coverage (fraction of commands accepted)",
        ylabel="error risk among accepted commands",
        title=title,
        xlim=(0, 1),
        ylim=(0, max(0.05, min(1.0, float(np.max(risk)) * 1.1))),
    )
    _style_axis(axis)
    return _save(fig, path)


def _validated_confusion(matrix: ArrayLike, name: str) -> NDArray[np.float64]:
    array = _finite_array(matrix, name, ndim=2)
    if array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square")
    if np.any(array < 0):
        raise ValueError(f"{name} must contain non-negative counts")
    return array


def plot_command_confusions(
    actual_confusion: ArrayLike,
    round_trip_confusion: ArrayLike,
    class_names: Sequence[str],
    path: str | Path,
    *,
    normalize: bool = True,
    title: str = "Simulated command decoding and round-trip interpretation",
) -> Path:
    """Compare actual-command and round-trip command confusion matrices."""
    actual = _validated_confusion(actual_confusion, "actual_confusion")
    round_trip = _validated_confusion(round_trip_confusion, "round_trip_confusion")
    if actual.shape != round_trip.shape:
        raise ValueError("actual and round-trip confusion matrices must have matching shapes")
    if len(class_names) != actual.shape[0] or any(not str(name) for name in class_names):
        raise ValueError("class_names must contain one non-empty name per class")

    matrices = []
    for matrix in (actual, round_trip):
        if normalize:
            row_sums = matrix.sum(axis=1, keepdims=True)
            matrices.append(
                np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
            )
        else:
            matrices.append(matrix)
    maximum = 1.0 if normalize else max(float(np.max(matrix)) for matrix in matrices)
    maximum = max(maximum, np.finfo(float).eps)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)
    subtitles = (
        "observed response → decoded command",
        "forecast response → decoded command",
    )
    image = None
    for axis, matrix, subtitle in zip(axes, matrices, subtitles, strict=True):
        image = axis.imshow(matrix, cmap="Blues", norm=Normalize(vmin=0, vmax=maximum))
        axis.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set(xlabel="decoded command", ylabel="source command", title=subtitle)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                label = f"{matrix[row, column]:.2f}" if normalize else f"{matrix[row, column]:g}"
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=("white" if matrix[row, column] > maximum * 0.55 else "#222222"),
                )
    fig.suptitle(title)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.78, label="row fraction" if normalize else "count")
    return _save(fig, path)


def plot_channel_importance(
    channel_names: Sequence[str],
    importance: ArrayLike,
    path: str | Path,
    *,
    uncertainty: ArrayLike | None = None,
    sort: bool = True,
    title: str = "Channel importance for simulated cortical telemetry",
) -> Path:
    """Plot signed channel importance with optional symmetric uncertainty."""
    importance_array = _finite_array(importance, "importance", ndim=1)
    if len(channel_names) != importance_array.size or any(not str(name) for name in channel_names):
        raise ValueError("channel_names must contain one non-empty name per importance value")
    uncertainty_array = None
    if uncertainty is not None:
        uncertainty_array = _finite_array(uncertainty, "uncertainty", ndim=1)
        if uncertainty_array.shape != importance_array.shape:
            raise ValueError("uncertainty must have the same shape as importance")
        if np.any(uncertainty_array < 0):
            raise ValueError("uncertainty must be non-negative")
    order = np.argsort(np.abs(importance_array)) if sort else np.arange(importance_array.size)
    ordered_names = np.asarray(channel_names, dtype=object)[order]
    ordered_importance = importance_array[order]
    ordered_uncertainty = None if uncertainty_array is None else uncertainty_array[order]

    height = max(3.4, 0.38 * importance_array.size + 1.5)
    fig, axis = plt.subplots(figsize=(7.4, height), constrained_layout=True)
    positions = np.arange(importance_array.size)
    colors = np.where(ordered_importance >= 0, _COLORS[0], _COLORS[1])
    axis.barh(
        positions,
        ordered_importance,
        xerr=ordered_uncertainty,
        color=colors,
        alpha=0.85,
        error_kw={"ecolor": "#333333", "capsize": 2},
    )
    axis.axvline(0, color="#444444", linewidth=0.8)
    axis.set_yticks(positions, ordered_names)
    axis.set(xlabel="importance (signed model units)", title=title)
    _style_axis(axis)
    return _save(fig, path)


def plot_2d_embedding(
    embedding: ArrayLike,
    labels: ArrayLike,
    class_names: Sequence[str],
    path: str | Path,
    *,
    title: str = "Learned representation of simulated telemetry",
) -> Path:
    """Plot a provided two-dimensional embedding colored by command label."""
    points = _finite_array(embedding, "embedding", ndim=2)
    if points.shape[1] != 2:
        raise ValueError("embedding must have shape (observations, 2)")
    raw_labels = np.asarray(labels)
    if raw_labels.ndim != 1 or raw_labels.size == 0 or raw_labels.size != points.shape[0]:
        raise ValueError("labels must be non-empty and match embedding rows")
    if not np.issubdtype(raw_labels.dtype, np.integer):
        raise TypeError("labels must contain integer class indices")
    label_array = raw_labels.astype(np.int64, copy=False)
    if len(class_names) < 1 or any(not str(name) for name in class_names):
        raise ValueError("class_names must contain non-empty strings")
    if np.any(label_array < 0) or np.any(label_array >= len(class_names)):
        raise ValueError("labels contain an index outside class_names")

    fig, axis = plt.subplots(figsize=(6.8, 5.7), constrained_layout=True)
    for label in np.unique(label_array):
        selected = label_array == label
        axis.scatter(
            points[selected, 0],
            points[selected, 1],
            s=28,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            color=_COLORS[int(label) % len(_COLORS)],
            label=class_names[int(label)],
        )
    axis.set(xlabel="embedding dimension 1", ylabel="embedding dimension 2", title=title)
    axis.legend(frameon=False, markerscale=1.2)
    _style_axis(axis)
    return _save(fig, path)


def plot_latency_distribution(
    latencies_seconds: ArrayLike,
    path: str | Path,
    *,
    budget_ms: float | None = None,
    title: str = "Simulated telemetry inference latency distribution",
) -> Path:
    """Plot per-call latency and optionally mark an engineering budget."""
    latencies = _finite_array(latencies_seconds, "latencies_seconds", ndim=1)
    if np.any(latencies <= 0):
        raise ValueError("latencies_seconds must be strictly positive")
    if budget_ms is not None and (not np.isfinite(budget_ms) or budget_ms <= 0):
        raise ValueError("budget_ms must be finite and strictly positive")
    milliseconds = latencies * 1000.0
    bins = min(30, max(5, int(np.ceil(np.sqrt(milliseconds.size)))))
    fig, axis = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)
    axis.hist(milliseconds, bins=bins, color=_COLORS[0], alpha=0.8, edgecolor="white")
    p50 = float(np.percentile(milliseconds, 50))
    p95 = float(np.percentile(milliseconds, 95))
    axis.axvline(p50, color="#222222", linestyle="-", linewidth=1.4, label=f"p50: {p50:.2f} ms")
    axis.axvline(p95, color=_COLORS[1], linestyle="--", linewidth=1.6, label=f"p95: {p95:.2f} ms")
    if budget_ms is not None:
        axis.axvline(
            budget_ms,
            color=_COLORS[2],
            linestyle=":",
            linewidth=2.0,
            label=f"budget: {budget_ms:.2f} ms",
        )
    axis.set(xlabel="latency per inference call (ms)", ylabel="count", title=title)
    axis.legend(frameon=False)
    _style_axis(axis)
    return _save(fig, path)


def plot_corruption_robustness(
    severity: ArrayLike,
    score: ArrayLike,
    path: str | Path,
    *,
    uncertainty: ArrayLike | None = None,
    baseline_score: ArrayLike | None = None,
    severity_label: str = "corrupted sample fraction",
    score_label: str = "forecast skill",
    title: str = "Robustness to simulated telemetry corruption",
) -> Path:
    """Plot model performance as an acquisition corruption is increased."""
    arrays = _matching_1d(severity=severity, score=score)
    if np.any(np.diff(arrays["severity"]) < 0):
        raise ValueError("severity must be non-decreasing")
    uncertainty_array = None
    if uncertainty is not None:
        uncertainty_array = _finite_array(uncertainty, "uncertainty", ndim=1)
        if uncertainty_array.shape != arrays["score"].shape:
            raise ValueError("uncertainty must have the same shape as score")
        if np.any(uncertainty_array < 0):
            raise ValueError("uncertainty must be non-negative")
    baseline_array = None
    if baseline_score is not None:
        baseline_array = _finite_array(baseline_score, "baseline_score", ndim=1)
        if baseline_array.shape != arrays["score"].shape:
            raise ValueError("baseline_score must have the same shape as score")

    fig, axis = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    axis.errorbar(
        arrays["severity"],
        arrays["score"],
        yerr=uncertainty_array,
        color=_COLORS[0],
        marker="o",
        linewidth=1.9,
        capsize=3,
        label="telemetry model",
    )
    if baseline_array is not None:
        axis.plot(
            arrays["severity"],
            baseline_array,
            color=_COLORS[1],
            marker="s",
            linestyle="--",
            linewidth=1.6,
            label="baseline",
        )
    axis.set(xlabel=severity_label, ylabel=score_label, title=title)
    axis.legend(frameon=False)
    _style_axis(axis)
    return _save(fig, path)


def plot_confidence_interval_forest(
    labels: Sequence[str],
    estimates: ArrayLike,
    lower_bounds: ArrayLike,
    upper_bounds: ArrayLike,
    path: str | Path,
    *,
    reference: float | None = None,
    x_label: str = "metric estimate with confidence interval",
    title: str = "Held-out-subject simulated telemetry results",
) -> Path:
    """Plot headline estimates with subject-cluster confidence intervals."""
    arrays = _matching_1d(
        estimates=estimates,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    if len(labels) != arrays["estimates"].size or any(not str(label) for label in labels):
        raise ValueError("labels must contain one non-empty name per estimate")
    if np.any(arrays["lower_bounds"] > arrays["estimates"]) or np.any(
        arrays["estimates"] > arrays["upper_bounds"]
    ):
        raise ValueError("each estimate must lie within its lower and upper bounds")
    if reference is not None and not np.isfinite(reference):
        raise ValueError("reference must be finite")

    positions = np.arange(arrays["estimates"].size)
    xerr = np.vstack(
        (
            arrays["estimates"] - arrays["lower_bounds"],
            arrays["upper_bounds"] - arrays["estimates"],
        )
    )
    height = max(3.4, 0.55 * len(labels) + 1.5)
    fig, axis = plt.subplots(figsize=(7.8, height), constrained_layout=True)
    axis.errorbar(
        arrays["estimates"],
        positions,
        xerr=xerr,
        fmt="o",
        color=_COLORS[0],
        ecolor=_COLORS[0],
        elinewidth=2,
        capsize=4,
        markersize=6,
    )
    if reference is not None:
        axis.axvline(reference, color="#555555", linestyle="--", linewidth=1.2, label="reference")
        axis.legend(frameon=False)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set(xlabel=x_label, title=title)
    _style_axis(axis)
    return _save(fig, path)


def plot_actual_and_round_trip_confusion(
    actual_confusion: ArrayLike,
    round_trip_confusion: ArrayLike,
    class_names: Sequence[str],
    path: str | Path,
    *,
    normalize: bool = True,
) -> Path:
    """Compatibility wrapper with an explicit actual/round-trip name."""
    return plot_command_confusions(
        actual_confusion,
        round_trip_confusion,
        class_names,
        path,
        normalize=normalize,
    )


def plot_headline_metrics(
    labels: Sequence[str],
    estimates: ArrayLike,
    lower_bounds: ArrayLike,
    upper_bounds: ArrayLike,
    path: str | Path,
    *,
    reference: float | None = None,
) -> Path:
    """Compatibility wrapper for the confidence-interval headline figure."""
    return plot_confidence_interval_forest(
        labels,
        estimates,
        lower_bounds,
        upper_bounds,
        path,
        reference=reference,
    )
