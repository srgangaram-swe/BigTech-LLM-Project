"""Command-line interface for SynaptiCast (Typer).

Examples
--------
    neuro-llm-lab run-full-pipeline --config configs/example.yaml
    neuro-llm-lab generate-data --config configs/smoke.yaml
    neuro-llm-lab train-baseline --config configs/example.yaml --set model.baseline_algo=gboost
    neuro-llm-lab pretrain-transformer --config configs/example.yaml
    neuro-llm-lab finetune-transformer --config configs/example.yaml
"""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from neuro_llm_lab import __version__
from neuro_llm_lab.config import Config
from neuro_llm_lab.logging_utils import get_logger, setup_logging

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Leakage-safe neural telemetry decoding, forecasting, and research platform.",
)
console = Console()
logger = get_logger(__name__)

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to a YAML config file.")
SetOpt = typer.Option(None, "--set", "-s", help="Override e.g. training.epochs=3 (repeatable).")


def _load(config: str | None, overrides: list[str] | None) -> Config:
    setup_logging()
    cfg = Config.load(config, overrides)
    return cfg


def _tracker_run(cfg: Config, stage: str):
    from neuro_llm_lab.env import collect_hardware_info, resolve_device
    from neuro_llm_lab.pipeline import make_paths
    from neuro_llm_lab.tracking import create_tracker

    paths = make_paths(cfg)
    hw = collect_hardware_info(resolve_device(cfg.training.device)).to_dict()
    tracker = create_tracker(
        cfg.tracking.backend, paths.runs, cfg.tracking.experiment, cfg.tracking.tags
    )
    return (
        tracker.start_run(cfg.tracking.run_name or stage, config=cfg.to_dict(), hardware=hw),
        paths,
    )


def _print_metrics(title: str, metrics: dict) -> None:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"SynaptiCast {__version__}")


@app.command()
def info(config: str | None = ConfigOpt) -> None:
    """Show hardware, device, and resolved configuration summary."""
    from neuro_llm_lab.env import collect_hardware_info, resolve_device

    cfg = _load(config, None)
    hw = collect_hardware_info(resolve_device(cfg.training.device)).to_dict()
    _print_metrics("Hardware / Environment", dict(hw.items()))
    console.print(
        f"[bold]Model:[/bold] {cfg.model.kind} | dataset: {cfg.data.name} "
        f"({cfg.data.n_trials} trials, {cfg.data.n_channels} ch)"
    )


@app.command("generate-data")
def generate_data(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Generate and persist the synthetic neural dataset."""
    from neuro_llm_lab.pipeline import make_paths, stage_generate_data

    cfg = _load(config, set_)
    paths = make_paths(cfg)
    raw = stage_generate_data(cfg, paths)
    console.print(f"[green]Generated[/green] {raw.n_trials} trials -> {paths.raw}")


@app.command("preprocess-data")
def preprocess_data(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Filter, normalize, and window the raw dataset."""
    from neuro_llm_lab.pipeline import make_paths, stage_preprocess

    cfg = _load(config, set_)
    paths = make_paths(cfg)
    _, windowed, _ = stage_preprocess(cfg, paths)
    console.print(f"[green]Windowed[/green] -> {windowed.n_windows} windows at {paths.processed}")


@app.command("train-baseline")
def train_baseline(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Train the classical ML baseline on handcrafted features."""
    from neuro_llm_lab.pipeline import stage_train_baseline

    cfg = _load(config, set_)
    run, paths = _tracker_run(cfg, "train-baseline")
    try:
        out = stage_train_baseline(cfg, paths, run=run)
    finally:
        run.finish()
    _print_metrics("Baseline test metrics", out["metrics"])


@app.command("train-cnn")
def train_cnn(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Train the 1D CNN / CNN-LSTM model."""
    from neuro_llm_lab.pipeline import stage_train_deep

    cfg = _load(config, set_)
    run, paths = _tracker_run(cfg, "train-cnn")
    try:
        out = stage_train_deep(cfg, "cnn", paths, run=run)
    finally:
        run.finish()
    _print_metrics("CNN test metrics", out["metrics"])


@app.command("pretrain-transformer")
def pretrain_transformer(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Self-supervised pretraining of the transformer encoder."""
    from neuro_llm_lab.pipeline import stage_pretrain_transformer

    cfg = _load(config, set_)
    run, paths = _tracker_run(cfg, "pretrain-transformer")
    try:
        out = stage_pretrain_transformer(cfg, paths, run=run)
    finally:
        run.finish()
    console.print(
        f"[green]Pretrained[/green] (final SSL loss {out.get('ssl_loss'):.4f}) "
        f"-> {out['pretrained_path']}"
    )


@app.command("finetune-transformer")
def finetune_transformer(config: str | None = ConfigOpt, set_: list[str] | None = SetOpt) -> None:
    """Fine-tune the (optionally pretrained) transformer for classification."""
    from neuro_llm_lab.pipeline import stage_finetune_transformer

    cfg = _load(config, set_)
    run, paths = _tracker_run(cfg, "finetune-transformer")
    try:
        out = stage_finetune_transformer(cfg, paths, run=run)
    finally:
        run.finish()
    _print_metrics("Transformer (finetuned) test metrics", out["metrics"])


@app.command("evaluate-model")
def evaluate_model(
    model: str = typer.Option("transformer", "--model", "-m", help="baseline | cnn | transformer"),
    config: str | None = ConfigOpt,
    set_: list[str] | None = SetOpt,
) -> None:
    """Evaluate a previously trained model on the test split."""
    import torch

    from neuro_llm_lab.data.dataset import make_dataloaders
    from neuro_llm_lab.env import resolve_device
    from neuro_llm_lab.models.baseline import ClassicalBaseline
    from neuro_llm_lab.models.factory import build_deep_model
    from neuro_llm_lab.pipeline import _deep_test_metrics, _ensure_processed, make_paths
    from neuro_llm_lab.signalproc.features import extract_trial_features
    from neuro_llm_lab.training.trainer import SupervisedTrainer

    cfg = _load(config, set_)
    paths = make_paths(cfg)
    processed, windowed = _ensure_processed(cfg, paths)
    n_classes = len(windowed.classes)

    if model == "baseline":
        bl = ClassicalBaseline.load(paths.models / "baseline.pkl")
        te = processed.split_indices("test")
        Xf = extract_trial_features(processed.X[te], processed.fs)
        proba = bl.predict_proba(Xf)
        from neuro_llm_lab.evaluation.metrics import classification_metrics

        metrics = classification_metrics(
            processed.y[te], proba.argmax(1), proba, n_classes, prefix="test_"
        )
    else:
        device = resolve_device(cfg.training.device)
        net = build_deep_model(
            cfg.model if cfg.model.kind == model else _with_kind(cfg, model),
            windowed.n_channels,
            windowed.window_size,
            n_classes,
        )
        ckpt = paths.models / model / "best.pt"
        if not ckpt.exists():
            raise typer.BadParameter(f"No checkpoint at {ckpt}; train the model first.")
        blob = torch.load(ckpt, map_location=device, weights_only=True)
        net.load_state_dict(blob["model_state"])
        trainer = SupervisedTrainer(net, cfg.training, device, n_classes)
        loaders = make_dataloaders(windowed, cfg.training.batch_size)
        metrics, _, _ = _deep_test_metrics(trainer, loaders, windowed, n_classes)

    (paths.models / f"{model}_eval.json").write_text(json.dumps(metrics, indent=2))
    _print_metrics(f"{model} test metrics", metrics)


@app.command("generate-report")
def generate_report_cmd(
    config: str | None = ConfigOpt,
    set_: list[str] | None = SetOpt,
    fmt: str = typer.Option("both", help="md | html | both"),
) -> None:
    """Assemble a report from previously saved metrics (no retraining)."""
    from neuro_llm_lab.data.io import dataset_fingerprint
    from neuro_llm_lab.pipeline import _headline_metrics, make_paths
    from neuro_llm_lab.reports.generator import ReportContext, generate_report

    cfg = _load(config, set_)
    paths = make_paths(cfg)
    ctx = ReportContext(config=cfg.to_dict())
    ctx.dataset = {"name": cfg.data.name, "fingerprint": dataset_fingerprint(cfg.data)}
    # Pull whatever metrics files exist.
    for label, fname in [
        (f"baseline ({cfg.model.baseline_algo})", "baseline_metrics.json"),
        ("cnn", "cnn/test_metrics.json"),
        ("transformer", "transformer/test_metrics.json"),
    ]:
        fp = paths.models / fname
        if fp.exists():
            ctx.add_result(label, _headline_metrics(json.loads(fp.read_text())))
    # Reuse existing figures if present.
    fig_dir = paths.reports / "figures"
    if fig_dir.exists():
        for png in sorted(fig_dir.glob("*.png")):
            ctx.add_figure(png.stem.replace("_", " ").title(), png, rel_to=paths.reports)
    written = generate_report(ctx, paths.reports, fmt=fmt)
    console.print(f"[green]Report written[/green] -> {list(written.values())}")


@app.command("run-full-pipeline")
def run_full_pipeline_cmd(
    config: str | None = ConfigOpt,
    set_: list[str] | None = SetOpt,
    no_pretrain: bool = typer.Option(False, "--no-pretrain", help="Skip SSL pretraining."),
    fmt: str = typer.Option("both", help="Report format: md | html | both"),
) -> None:
    """Run the entire pipeline end-to-end and emit a report."""
    from neuro_llm_lab.pipeline import run_full_pipeline

    cfg = _load(config, set_)
    out = run_full_pipeline(cfg, do_pretrain=not no_pretrain, report_fmt=fmt)
    table = Table(title="Pipeline results", header_style="bold green")
    table.add_column("model")
    table.add_column("test accuracy", justify="right")
    table.add_column("test f1 (macro)", justify="right")
    for r in out["context"].results:
        acc = next((v for k, v in r["metrics"].items() if k.endswith("accuracy")), float("nan"))
        f1 = next((v for k, v in r["metrics"].items() if k.endswith("f1_macro")), float("nan"))
        table.add_row(r["name"], f"{acc:.4f}", f"{f1:.4f}")
    console.print(table)
    console.print(f"[bold]Report:[/bold] {out['report']}")
    console.print(f"[bold]Run dir:[/bold] {out['run_dir']}")


@app.command("run-telemetry")
def run_telemetry_cmd(
    config: str = typer.Option(
        "configs/telemetry.yaml",
        "--config",
        "-c",
        help="Typed SynaptiCast telemetry YAML config.",
    ),
) -> None:
    """Run the subject-held-out decoding and probabilistic forecast benchmark."""
    from neuro_llm_lab.telemetry.config import TelemetryExperimentConfig
    from neuro_llm_lab.telemetry.pipeline import run_telemetry_experiment

    setup_logging()
    telemetry_config = TelemetryExperimentConfig.load(config)
    summary = run_telemetry_experiment(telemetry_config)
    metrics = summary["metrics"]
    table = Table(title="SynaptiCast held-out-subject evidence", header_style="bold cyan")
    table.add_column("question")
    table.add_column("metric", justify="right")
    table.add_row(
        "observed response → command",
        f"accuracy {metrics['response_decoder']['accuracy']:.3f}",
    )
    table.add_row(
        "past + command → future response",
        f"forecast skill {metrics['forecast']['skill_vs_baseline']:.3f}",
    )
    table.add_row(
        "forecast → independently decoded command",
        f"round-trip {metrics['round_trip']['accuracy']:.3f}",
    )
    table.add_row(
        "warm CPU inference",
        f"p95 {metrics['latency']['latency_p95_ms']:.3f} ms",
    )
    console.print(table)
    console.print(
        "[yellow]Simulation only:[/yellow] not clinical, stimulation-safety, or "
        "biological-comprehension evidence."
    )
    console.print(f"[bold]Report:[/bold] {telemetry_config.output_dir}/report.md")


def _with_kind(cfg: Config, kind: str):
    import dataclasses

    return dataclasses.replace(cfg.model, kind=kind)


if __name__ == "__main__":  # pragma: no cover
    app()
