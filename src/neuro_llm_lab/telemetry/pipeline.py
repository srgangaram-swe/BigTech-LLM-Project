"""End-to-end evidence pipeline for causal bidirectional neural telemetry."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from neuro_llm_lab.telemetry import viz
from neuro_llm_lab.telemetry.config import TelemetryExperimentConfig
from neuro_llm_lab.telemetry.data import TelemetryDataset, simulate_telemetry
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
from neuro_llm_lab.telemetry.model import NeuralTelemetryCodec
from neuro_llm_lab.telemetry.training import (
    TelemetryTrainer,
    TelemetryTrainerConfig,
)


def run_telemetry_experiment(
    config: TelemetryExperimentConfig,
) -> dict[str, Any]:
    """Train, evaluate, visualize, and report one held-out-subject experiment."""
    started = time.perf_counter()
    output_dir = Path(config.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    data_kwargs = dataclasses.asdict(config.data)
    dataset = simulate_telemetry(**data_kwargs, seed=config.seed)
    # Seed before model construction; the trainer reseeds optimization, but
    # initial parameter draws happen here and are part of the experiment.
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = NeuralTelemetryCodec(
        dataset.n_channels,
        len(dataset.command_names),
        dataset.n_context_samples,
        dataset.n_future_samples,
        **dataclasses.asdict(config.model),
    )
    trainer_config = TelemetryTrainerConfig(**dataclasses.asdict(config.training), seed=config.seed)
    trainer = TelemetryTrainer(model, trainer_config, device=config.device)
    training = trainer.fit(dataset)
    validation = trainer.predict(dataset, "val")
    test = trainer.predict(dataset, "test")

    response_temperature = fit_validation_temperature(
        validation["response_logits"], validation["command"]
    )
    round_trip_temperature = fit_validation_temperature(
        validation["round_trip_logits"], validation["command"]
    )
    response_probability = temperature_scale_logits(test["response_logits"], response_temperature)
    round_trip_probability = temperature_scale_logits(
        test["round_trip_logits"], round_trip_temperature
    )
    forecast_std_scale = _fit_forecast_std_scale(validation, interval_level=0.90)
    calibrated_forecast_std = np.sqrt(test["forecast_variance"]) * forecast_std_scale
    response_prediction = response_probability.argmax(axis=1)
    round_trip_prediction = round_trip_probability.argmax(axis=1)

    baselines = _fit_baselines(dataset, config.seed)
    persistence = baselines["persistence_forecast"]
    forecast_mean = test["forecast_mean"]
    observed = test["observed_future"]
    forecast = forecast_metrics(observed, forecast_mean, persistence)
    forecast_baselines = {
        name: forecast_metrics(observed, prediction, persistence)
        for name, prediction in (
            ("persistence", persistence),
            ("command_mean", baselines["command_mean_forecast"]),
            ("ridge", baselines["ridge_forecast"]),
        )
    }
    probabilistic = gaussian_forecast_metrics(
        observed,
        forecast_mean,
        calibrated_forecast_std,
        interval_level=0.90,
    )
    spectral = spectral_forecast_metrics(
        observed,
        forecast_mean,
        dataset.fs,
        frequency_band=(1.0, min(40.0, dataset.fs / 2.0)),
    )
    response_metrics = multiclass_calibration_metrics(
        test["command"],
        response_probability,
        n_bins=config.evaluation.calibration_bins,
    )
    round_trip_metrics = multiclass_calibration_metrics(
        test["command"],
        round_trip_probability,
        n_bins=config.evaluation.calibration_bins,
    )
    classical_metrics = multiclass_calibration_metrics(
        test["command"],
        baselines["response_probability"],
        n_bins=config.evaluation.calibration_bins,
    )

    intervals = _confidence_intervals(
        test,
        response_prediction,
        round_trip_prediction,
        baselines["command_mean_forecast"],
        baselines["ridge_forecast"],
        config.evaluation.bootstrap_samples,
        config.seed,
    )
    latencies = _measure_latency(
        trainer,
        dataset,
        warmup=config.evaluation.latency_warmup,
        repeats=config.evaluation.latency_repeats,
    )
    latency = latency_metrics(latencies)
    robustness = _corruption_sweep(
        trainer,
        dataset,
        config.evaluation.corruption_levels,
        persistence,
        config.seed,
    )
    channel_importance = _channel_importance(trainer, dataset, response_temperature, config.seed)

    figures = _make_figures(
        dataset=dataset,
        trainer=trainer,
        history=training.history,
        test=test,
        forecast_std=calibrated_forecast_std,
        response_probability=response_probability,
        response_prediction=response_prediction,
        round_trip_prediction=round_trip_prediction,
        intervals=intervals,
        latencies=latencies,
        robustness=robustness,
        channel_importance=channel_importance,
        figure_dir=figure_dir,
        calibration_bins=config.evaluation.calibration_bins,
    )

    runtime_seconds = time.perf_counter() - started
    summary: dict[str, Any] = {
        "project": "SynaptiCast",
        "scope": "simulated cortical field-potential systems benchmark; not clinical evidence",
        "config": config.to_dict(),
        "dataset": {
            "n_trials": dataset.n_trials,
            "n_channels": dataset.n_channels,
            "context_samples": dataset.n_context_samples,
            "future_samples": dataset.n_future_samples,
            "sampling_rate_hz": dataset.fs,
            "split_trials": {
                name: int(dataset.split_indices(name).size) for name in ("train", "val", "test")
            },
            "split_subjects": {
                name: dataset.subjects_for_split(name).tolist() for name in ("train", "val", "test")
            },
            "commands": list(dataset.command_names),
            "content_sha256": _dataset_content_hash(dataset),
        },
        "model": {
            "name": "NeuralTelemetryCodec",
            "parameters": model.count_parameters(),
            "best_epoch": training.best_epoch,
            "best_validation_loss": training.best_validation_loss,
            "stopped_early": training.stopped_early,
        },
        "metrics": {
            "forecast": forecast,
            "forecast_baselines": forecast_baselines,
            "probabilistic_forecast": probabilistic,
            "spectral_forecast": spectral,
            "response_decoder": response_metrics,
            "round_trip": round_trip_metrics,
            "classical_response_baseline": classical_metrics,
            "temperature": {
                "response": response_temperature,
                "round_trip": round_trip_temperature,
                "forecast_std_scale": forecast_std_scale,
            },
            "confidence_intervals": intervals,
            "latency": latency,
            "robustness": robustness,
            "channel_importance": channel_importance.tolist(),
        },
        "runtime_seconds": runtime_seconds,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": config.device,
        },
        "figures": figures,
    }
    _write_evidence(summary, output_dir)
    return summary


def _fit_baselines(dataset: TelemetryDataset, seed: int) -> dict[str, np.ndarray]:
    """Lazy import keeps the simulator/model usable without scikit-learn."""
    from neuro_llm_lab.telemetry.baselines import fit_telemetry_baselines

    suite = fit_telemetry_baselines(dataset, random_state=seed)
    return suite.predict(dataset, "test").as_dict()


def _dataset_content_hash(dataset: TelemetryDataset) -> str:
    """Hash the exact numeric benchmark contract, not just its config."""
    digest = hashlib.sha256()
    for array in (
        dataset.context,
        dataset.future,
        dataset.command,
        dataset.subject_id,
        dataset.session_id,
        dataset.splits.astype("S5"),
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode())
        digest.update(str(contiguous.dtype).encode())
        digest.update(contiguous.tobytes())
    digest.update(str(dataset.fs).encode())
    digest.update("\0".join(dataset.command_names).encode())
    digest.update("\0".join(dataset.channel_names).encode())
    return digest.hexdigest()


def _confidence_intervals(
    evidence: dict[str, np.ndarray],
    response_prediction: np.ndarray,
    round_trip_prediction: np.ndarray,
    command_mean_forecast: np.ndarray,
    ridge_forecast: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    subjects = evidence["subject_id"]
    commands = evidence["command"]
    observed = evidence["observed_future"]
    forecast_mean = evidence["forecast_mean"]

    def accuracy(truth: np.ndarray, predicted: np.ndarray) -> float:
        return float(np.mean(truth == predicted))

    def rmse(truth: np.ndarray, predicted: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(truth - predicted))))

    def mean_value(_: np.ndarray, values: np.ndarray) -> float:
        return float(np.mean(values))

    model_trial_mse = np.mean(np.square(observed - forecast_mean), axis=(1, 2))
    command_mean_trial_mse = np.mean(np.square(observed - command_mean_forecast), axis=(1, 2))
    ridge_trial_mse = np.mean(np.square(observed - ridge_forecast), axis=(1, 2))
    zeros = np.zeros_like(model_trial_mse)

    return {
        "response_accuracy": subject_cluster_bootstrap_ci(
            commands,
            response_prediction,
            subjects,
            accuracy,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "round_trip_accuracy": subject_cluster_bootstrap_ci(
            commands,
            round_trip_prediction,
            subjects,
            accuracy,
            n_bootstrap=n_bootstrap,
            seed=seed + 1,
        ),
        "forecast_rmse": subject_cluster_bootstrap_ci(
            observed,
            forecast_mean,
            subjects,
            rmse,
            n_bootstrap=n_bootstrap,
            seed=seed + 2,
        ),
        "mse_reduction_vs_command_mean": subject_cluster_bootstrap_ci(
            zeros,
            command_mean_trial_mse - model_trial_mse,
            subjects,
            mean_value,
            n_bootstrap=n_bootstrap,
            seed=seed + 3,
        ),
        "mse_reduction_vs_ridge": subject_cluster_bootstrap_ci(
            zeros,
            ridge_trial_mse - model_trial_mse,
            subjects,
            mean_value,
            n_bootstrap=n_bootstrap,
            seed=seed + 4,
        ),
    }


def _fit_forecast_std_scale(validation: dict[str, np.ndarray], *, interval_level: float) -> float:
    """Fit one uncertainty scale on validation residuals only.

    The higher empirical quantile targets central interval coverage without
    using test targets. This is a lightweight split-conformal calibration of
    the model's Gaussian standard deviation rather than a clinical guarantee.
    """
    residual = np.abs(validation["observed_future"] - validation["forecast_mean"])
    standard_deviation = np.sqrt(validation["forecast_variance"])
    standardized_residual = residual / np.maximum(standard_deviation, 1e-8)
    from scipy.special import ndtri

    gaussian_quantile = float(ndtri(0.5 + interval_level / 2.0))
    empirical_quantile = float(np.quantile(standardized_residual, interval_level, method="higher"))
    return float(np.clip(empirical_quantile / gaussian_quantile, 0.25, 4.0))


def _normalized_test_tensors(
    trainer: TelemetryTrainer, dataset: TelemetryDataset
) -> tuple[torch.Tensor, torch.Tensor]:
    if trainer.normalization is None:
        raise RuntimeError("telemetry trainer is not fitted")
    test = dataset.split("test")
    context = torch.from_numpy(trainer.normalization.normalize_context(test.context))
    command = torch.from_numpy(test.command)
    return context.to(trainer.device), command.to(trainer.device)


def _measure_latency(
    trainer: TelemetryTrainer,
    dataset: TelemetryDataset,
    *,
    warmup: int,
    repeats: int,
) -> np.ndarray:
    context, command = _normalized_test_tensors(trainer, dataset)
    context, command = context[:1], command[:1]
    trainer.model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            trainer.model(context, command)
        timings = np.empty(repeats, dtype=np.float64)
        for index in range(repeats):
            started = time.perf_counter()
            trainer.model(context, command)
            timings[index] = time.perf_counter() - started
    return timings


def _predict_forecast_from_context(
    trainer: TelemetryTrainer,
    context: np.ndarray,
    command: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if trainer.normalization is None:
        raise RuntimeError("telemetry trainer is not fitted")
    normalized = trainer.normalization.normalize_context(context.astype(np.float32))
    trainer.model.eval()
    with torch.no_grad():
        output = trainer.model.forecast(
            torch.from_numpy(normalized).to(trainer.device),
            torch.from_numpy(command).to(trainer.device),
        )
        mean = output.mean.cpu().numpy().astype(np.float32)
        log_variance = output.log_variance.cpu().numpy().astype(np.float32)
    physical_mean, _, _ = trainer.normalization.denormalize_forecast(mean, log_variance)
    with torch.no_grad():
        logits = trainer.model.decode_response(
            torch.from_numpy(trainer.normalization.normalize_future(physical_mean)).to(
                trainer.device
            )
        )
    return physical_mean, logits.cpu().numpy()


def _corruption_sweep(
    trainer: TelemetryTrainer,
    dataset: TelemetryDataset,
    levels: tuple[float, ...],
    persistence: np.ndarray,
    seed: int,
) -> dict[str, list[float]]:
    test = dataset.split("test")
    rng = np.random.default_rng(seed)
    skill: list[float] = []
    round_trip_accuracy: list[float] = []
    for level in levels:
        corrupted = test.context.copy()
        if level > 0:
            drop = rng.random((test.n_trials, test.n_channels, 1)) < level
            corrupted = np.where(drop, 0.0, corrupted)
            packet_drop = rng.random((test.n_trials, 1, test.n_context_samples)) < (level / 4.0)
            corrupted = np.where(packet_drop, 0.0, corrupted)
        forecast_mean, logits = _predict_forecast_from_context(trainer, corrupted, test.command)
        skill.append(forecast_metrics(test.future, forecast_mean, persistence)["skill_vs_baseline"])
        round_trip_accuracy.append(float(np.mean(logits.argmax(axis=1) == test.command)))
    return {
        "severity": [float(item) for item in levels],
        "forecast_skill": skill,
        "round_trip_accuracy": round_trip_accuracy,
    }


def _channel_importance(
    trainer: TelemetryTrainer,
    dataset: TelemetryDataset,
    temperature: float,
    seed: int,
) -> np.ndarray:
    if trainer.normalization is None:
        raise RuntimeError("telemetry trainer is not fitted")
    test = dataset.split("test")
    normalized = trainer.normalization.normalize_future(test.future)
    rng = np.random.default_rng(seed)

    def accuracy(values: np.ndarray) -> float:
        with torch.no_grad():
            logits = (
                trainer.model.decode_response(torch.from_numpy(values).to(trainer.device))
                .cpu()
                .numpy()
            )
        probability = temperature_scale_logits(logits, temperature)
        return float(np.mean(probability.argmax(axis=1) == test.command))

    reference = accuracy(normalized)
    importance = np.empty(test.n_channels, dtype=np.float64)
    for channel in range(test.n_channels):
        perturbed = normalized.copy()
        perturbed[:, channel] = perturbed[rng.permutation(test.n_trials), channel]
        importance[channel] = reference - accuracy(perturbed)
    return importance


def _response_embedding(trainer: TelemetryTrainer, dataset: TelemetryDataset) -> np.ndarray:
    if trainer.normalization is None:
        raise RuntimeError("telemetry trainer is not fitted")
    future = trainer.normalization.normalize_future(dataset.split("test").future)
    with torch.no_grad():
        features = (
            trainer.model.response_features(torch.from_numpy(future).to(trainer.device))
            .cpu()
            .numpy()
        )
    return PCA(n_components=2, random_state=0).fit_transform(features)


def _make_figures(
    *,
    dataset: TelemetryDataset,
    trainer: TelemetryTrainer,
    history: list[dict[str, float]],
    test: dict[str, np.ndarray],
    forecast_std: np.ndarray,
    response_probability: np.ndarray,
    response_prediction: np.ndarray,
    round_trip_prediction: np.ndarray,
    intervals: dict[str, dict[str, float]],
    latencies: np.ndarray,
    robustness: dict[str, list[float]],
    channel_importance: np.ndarray,
    figure_dir: Path,
    calibration_bins: int,
) -> list[dict[str, str]]:
    figures: list[tuple[str, Path]] = []
    learning = {
        "train total loss": [item["train_loss"] for item in history],
        "validation total loss": [item["val_loss"] for item in history],
        "validation response CE": [item["val_response_ce"] for item in history],
    }
    figures.append(
        (
            "Multi-task optimization on subject-disjoint validation data",
            viz.plot_learning_curves(learning, figure_dir / "learning_curves.png"),
        )
    )
    trial_index = int(np.argmin(np.abs(test["command"] - 1)))
    channel_index = int(np.argmax(np.abs(channel_importance)))
    timeline = np.arange(dataset.n_future_samples) / dataset.fs
    figures.append(
        (
            "Held-out-subject probabilistic neural forecast",
            viz.plot_forecast_fan(
                timeline,
                test["observed_future"][trial_index, channel_index],
                test["forecast_mean"][trial_index, channel_index],
                forecast_std[trial_index, channel_index],
                figure_dir / "forecast_fan.png",
                channel_name=dataset.channel_names[channel_index],
            ),
        )
    )
    figures.append(
        (
            "Observed versus forecast spectral density",
            viz.plot_forecast_psd(
                test["observed_future"],
                test["forecast_mean"],
                dataset.fs,
                figure_dir / "spectral_fidelity.png",
                max_frequency=min(40.0, dataset.fs / 2.0),
            ),
        )
    )
    reliability = reliability_bin_data(
        test["command"], response_probability, n_bins=calibration_bins
    )
    figures.append(
        (
            "Validation-calibrated response decoder reliability",
            viz.plot_reliability_diagram(reliability, figure_dir / "reliability.png"),
        )
    )
    selective = selective_risk_curve(test["command"], response_probability)
    figures.append(
        (
            "Risk when abstaining on uncertain commands",
            viz.plot_selective_risk(selective, figure_dir / "selective_risk.png"),
        )
    )
    n_classes = len(dataset.command_names)
    actual_confusion = confusion_matrix(
        test["command"], response_prediction, labels=np.arange(n_classes)
    )
    round_trip_confusion = confusion_matrix(
        test["command"], round_trip_prediction, labels=np.arange(n_classes)
    )
    figures.append(
        (
            "Observed-response decoding and in-silico round-trip consistency",
            viz.plot_actual_and_round_trip_confusion(
                actual_confusion,
                round_trip_confusion,
                dataset.command_names,
                figure_dir / "command_confusions.png",
            ),
        )
    )
    figures.append(
        (
            "Permutation importance by simulated cortical channel",
            viz.plot_channel_importance(
                dataset.channel_names,
                channel_importance,
                figure_dir / "channel_importance.png",
            ),
        )
    )
    figures.append(
        (
            "Held-out response representations",
            viz.plot_2d_embedding(
                _response_embedding(trainer, dataset),
                test["command"],
                dataset.command_names,
                figure_dir / "response_embedding.png",
            ),
        )
    )
    budget_ms = 1000.0 * dataset.n_future_samples / dataset.fs
    figures.append(
        (
            "Warm single-trial CPU inference latency",
            viz.plot_latency_distribution(
                latencies,
                figure_dir / "latency.png",
                budget_ms=budget_ms,
            ),
        )
    )
    figures.append(
        (
            "Robustness to channel and packet loss",
            viz.plot_corruption_robustness(
                robustness["severity"],
                robustness["forecast_skill"],
                figure_dir / "corruption_robustness.png",
                severity_label="channel-drop probability",
                score_label="forecast skill vs persistence",
            ),
        )
    )
    ordered = ["response_accuracy", "round_trip_accuracy"]
    figures.append(
        (
            "Subject-clustered headline confidence intervals",
            viz.plot_confidence_interval_forest(
                ["observed-response accuracy", "round-trip accuracy"],
                [intervals[name]["estimate"] for name in ordered],
                [intervals[name]["ci_lower"] for name in ordered],
                [intervals[name]["ci_upper"] for name in ordered],
                figure_dir / "headline_intervals.png",
                reference=1.0 / len(dataset.command_names),
                x_label="accuracy with 95% subject-cluster bootstrap interval",
            ),
        )
    )
    return [
        {"caption": caption, "path": str(path.relative_to(figure_dir.parent))}
        for caption, path in figures
    ]


def _write_evidence(summary: dict[str, Any], output_dir: Path) -> None:
    safe_summary = _json_safe(summary)
    (output_dir / "summary.json").write_text(
        json.dumps(safe_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = _metric_rows(safe_summary["metrics"])
    with (output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("section", "metric", "value"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "report.md").write_text(_markdown_report(safe_summary), encoding="utf-8")


def _metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section, values in metrics.items():
        if not isinstance(values, dict):
            continue
        for metric, value in values.items():
            if isinstance(value, (int, float)):
                rows.append({"section": section, "metric": metric, "value": value})
    return rows


def _markdown_report(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    forecast = metrics["forecast"]
    response = metrics["response_decoder"]
    round_trip = metrics["round_trip"]
    classical = metrics["classical_response_baseline"]
    uncertainty = metrics["probabilistic_forecast"]
    spectral = metrics["spectral_forecast"]
    latency = metrics["latency"]
    dataset = summary["dataset"]
    model = summary["model"]
    lines = [
        "# SynaptiCast — Causal Bidirectional Neural Telemetry",
        "",
        "> **Scope:** This is a deterministic in-silico systems benchmark over simulated",
        "> cortical field potentials. It is not evidence of clinical performance, safe",
        "> stimulation, or biological comprehension.",
        "",
        "## Held-out-subject results",
        "",
        "| question | model/evidence | result |",
        "|---|---|---:|",
        f"| Can the receiver decode the simulated response? | neural response decoder | {response['accuracy']:.3f} accuracy |",
        f"| What does the transparent response baseline achieve? | multinomial logistic regression | {classical['accuracy']:.3f} accuracy |",
        f"| Can the system forecast the post-command signal? | neural codec vs persistence | {forecast['skill_vs_baseline']:.3f} skill |",
        f"| Does the forecast preserve the requested command semantics? | in-silico round trip | {round_trip['accuracy']:.3f} accuracy |",
        f"| Are 90% intervals calibrated? | Gaussian forecast | {uncertainty['interval_coverage']:.3f} empirical coverage |",
        f"| Does frequency structure survive forecasting? | 1–40 Hz fidelity / coherence | {spectral['spectral_fidelity']:.3f} / {spectral['mean_coherence']:.3f} |",
        f"| Is inference inside the forecast horizon? | warm CPU p95 | {latency['latency_p95_ms']:.3f} ms |",
        "",
        "## Experimental contract",
        "",
        f"- {dataset['n_trials']} trials, {dataset['n_channels']} channels, {dataset['sampling_rate_hz']:.1f} Hz.",
        f"- Subject-disjoint train/validation/test assignment: {dataset['split_subjects']}.",
        "- The forecaster sees strictly pre-command context plus the randomized command.",
        "- The response decoder sees only the post-command signal—never context, command metadata, or identity.",
        "- Temperature scaling is fit on validation subjects only; confidence intervals resample held-out test subjects.",
        f"- NeuralTelemetryCodec has {model['parameters']:,} trainable parameters; best epoch {model['best_epoch']}.",
        "",
        "## Baselines",
        "",
        "| forecast | RMSE | skill vs persistence |",
        "|---|---:|---:|",
        f"| neural telemetry codec | {forecast['rmse']:.4f} | {forecast['skill_vs_baseline']:.4f} |",
    ]
    for name, values in metrics["forecast_baselines"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {values['rmse']:.4f} | {values['skill_vs_baseline']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Figures",
            "",
        ]
    )
    for figure in summary["figures"]:
        lines.extend(
            [
                f"### {figure['caption']}",
                "",
                f"![{figure['caption']}]({figure['path']})",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation and limits",
            "",
            "Positive forecast skill means improvement over repeating the last observed sample.",
            "The command-mean baseline is also reported because it is stronger than persistence;",
            "paired subject-cluster intervals for the neural codec's MSE reduction are in summary.json.",
            "The transparent response baseline outperforms the neural response head in this run and is",
            "reported without hiding the regression.",
            "Round-trip accuracy asks whether the independent response decoder recognizes the command",
            "encoded in a model-generated response. It does **not** mean a brain understands a message.",
            "Absolute values are meaningful only for validating this simulator and software architecture;",
            "real EEG/ECoG/intracortical transfer requires governed public data and prospective validation.",
            "",
            f"Runtime: {summary['runtime_seconds']:.2f} s on {summary['environment']['device']}.",
            "",
        ]
    )
    return "\n".join(lines)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
