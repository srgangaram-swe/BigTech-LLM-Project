"""High-level pipeline orchestration shared by the CLI and tests.

Each stage persists its outputs to disk so stages can run independently
(``generate-data`` -> ``preprocess-data`` -> ``train-*`` -> ``evaluate``), and
``run_full_pipeline`` chains them in-memory and emits a report. Keeping the glue
here (rather than in the CLI) makes the orchestration unit-testable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neuro_llm_lab.config import Config
from neuro_llm_lab.data.dataset import compute_class_weights, make_dataloaders
from neuro_llm_lab.data.io import dataset_fingerprint, load_raw_dataset, save_raw_dataset
from neuro_llm_lab.data.preprocessing import Normalizer, preprocess_dataset
from neuro_llm_lab.data.synthetic import RawDataset, generate_dataset
from neuro_llm_lab.data.windowing import WindowedDataset, window_dataset
from neuro_llm_lab.env import collect_hardware_info, resolve_device
from neuro_llm_lab.evaluation.metrics import (
    classification_metrics,
    confusion,
    reconstruction_metrics,
)
from neuro_llm_lab.evaluation.probe import class_separability, linear_probe, reduce_embeddings
from neuro_llm_lab.logging_utils import get_logger
from neuro_llm_lab.models.baseline import ClassicalBaseline
from neuro_llm_lab.models.factory import build_deep_model, count_parameters
from neuro_llm_lab.reports.generator import ReportContext, generate_report
from neuro_llm_lab.seed import seed_everything
from neuro_llm_lab.signalproc.features import extract_trial_features
from neuro_llm_lab.tracking import create_tracker
from neuro_llm_lab.training.ssl import SSLTrainer
from neuro_llm_lab.training.trainer import SupervisedTrainer

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


@dataclass
class Paths:
    name: str
    raw: Path
    processed: Path
    models: Path
    reports: Path
    runs: Path

    @property
    def windows_npz(self) -> Path:
        return self.processed / "windows.npz"

    @property
    def windows_meta(self) -> Path:
        return self.processed / "windows_meta.json"

    @property
    def processed_raw(self) -> Path:
        return self.processed / "processed_raw"

    @property
    def normalizer(self) -> Path:
        return self.processed / "normalizer.json"


def make_paths(cfg: Config) -> Paths:
    name = cfg.data.name
    p = Paths(
        name=name,
        raw=cfg.paths.resolve("raw_dir") / name,
        processed=cfg.paths.resolve("processed_dir") / name,
        models=cfg.paths.resolve("models_dir") / name,
        reports=cfg.paths.resolve("reports_dir") / name,
        runs=cfg.paths.resolve("runs_dir"),
    )
    for d in (p.raw, p.processed, p.models, p.reports, p.runs):
        d.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# Windowed dataset persistence
# --------------------------------------------------------------------------- #


def save_windowed(win: WindowedDataset, npz_path: Path, meta_path: Path) -> None:
    np.savez_compressed(
        npz_path,
        X=win.X,
        y=win.y,
        splits=win.splits,
        trial_id=win.trial_id,
        is_artifact=win.is_artifact,
    )
    meta_path.write_text(
        json.dumps(
            {
                "fs": win.fs,
                "classes": win.classes,
                "channel_names": win.channel_names,
                "window_size": win.window_size,
                "window_stride": win.window_stride,
            },
            indent=2,
        )
    )


def load_windowed(npz_path: Path, meta_path: Path) -> WindowedDataset:
    blob = np.load(npz_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text())
    return WindowedDataset(
        X=blob["X"],
        y=blob["y"],
        splits=blob["splits"].astype("<U5"),
        trial_id=blob["trial_id"],
        is_artifact=blob["is_artifact"],
        fs=meta["fs"],
        classes=meta["classes"],
        channel_names=meta["channel_names"],
        window_size=meta["window_size"],
        window_stride=meta["window_stride"],
    )


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def stage_generate_data(cfg: Config, paths: Paths | None = None) -> RawDataset:
    paths = paths or make_paths(cfg)
    seed_everything(cfg.seed)
    raw = generate_dataset(cfg.data)
    save_raw_dataset(raw, paths.raw, fmt=cfg.data.storage_format, cfg=cfg.data)
    logger.info("Dataset fingerprint: %s", dataset_fingerprint(cfg.data))
    return raw


def stage_preprocess(
    cfg: Config, paths: Paths | None = None, raw: RawDataset | None = None
) -> tuple[RawDataset, WindowedDataset, Normalizer]:
    paths = paths or make_paths(cfg)
    if raw is None:
        raw = load_raw_dataset(paths.raw)
    processed, normalizer = preprocess_dataset(raw, cfg.preprocess)
    windowed = window_dataset(processed, cfg.preprocess)
    save_raw_dataset(processed, paths.processed_raw, fmt="hdf5", cfg=cfg.data)
    save_windowed(windowed, paths.windows_npz, paths.windows_meta)
    paths.normalizer.write_text(json.dumps(normalizer.to_dict(), indent=2))
    return processed, windowed, normalizer


def _ensure_processed(cfg: Config, paths: Paths) -> tuple[RawDataset, WindowedDataset]:
    if paths.windows_npz.exists() and paths.processed_raw.exists():
        processed = load_raw_dataset(paths.processed_raw)
        windowed = load_windowed(paths.windows_npz, paths.windows_meta)
        return processed, windowed
    if not paths.raw.exists() or not (paths.raw / "manifest.json").exists():
        stage_generate_data(cfg, paths)
    processed, windowed, _ = stage_preprocess(cfg, paths)
    return processed, windowed


def stage_train_baseline(
    cfg: Config, paths: Paths | None = None, run: Any | None = None
) -> dict[str, Any]:
    paths = paths or make_paths(cfg)
    processed, _ = _ensure_processed(cfg, paths)
    fs = processed.fs

    tr = processed.split_indices("train")
    te = processed.split_indices("test")
    X_tr = extract_trial_features(processed.X[tr], fs)
    X_te = extract_trial_features(processed.X[te], fs)
    y_tr, y_te = processed.y[tr], processed.y[te]

    model = ClassicalBaseline(cfg.model.baseline_algo, seed=cfg.seed).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    pred = proba.argmax(axis=1)
    metrics = classification_metrics(y_te, pred, proba, len(processed.classes), prefix="test_")
    model_path = model.save(paths.models / "baseline.pkl")
    (paths.models / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    if run is not None:
        run.log_params({"model": "baseline", "algo": cfg.model.baseline_algo})
        run.log_metrics(metrics)
        run.log_artifact(model_path)
    logger.info(
        "Baseline (%s) test accuracy=%.4f", cfg.model.baseline_algo, metrics["test_accuracy"]
    )
    return {
        "metrics": metrics,
        "model_path": model_path,
        "y_true": y_te,
        "y_pred": pred,
        "proba": proba,
    }


def stage_train_deep(
    cfg: Config,
    kind: str,
    paths: Paths | None = None,
    run: Any | None = None,
    windowed: WindowedDataset | None = None,
) -> dict[str, Any]:
    paths = paths or make_paths(cfg)
    if windowed is None:
        _, windowed = _ensure_processed(cfg, paths)
    device = resolve_device(cfg.training.device)

    import dataclasses

    model_cfg = cfg.model if cfg.model.kind == kind else dataclasses.replace(cfg.model, kind=kind)

    loaders = make_dataloaders(windowed, cfg.training.batch_size, cfg.training.num_workers)
    n_classes = len(windowed.classes)
    model = build_deep_model(model_cfg, windowed.n_channels, windowed.window_size, n_classes)
    n_params = count_parameters(model)

    class_weights = compute_class_weights(windowed.split("train").y, n_classes)
    ckpt_dir = paths.models / kind
    trainer = SupervisedTrainer(
        model, cfg.training, device, n_classes, class_weights, ckpt_dir=ckpt_dir, run=run
    )
    if run is not None:
        run.log_params({"model": kind, "n_params": n_params, **_model_param_dict(model_cfg)})
    state = trainer.fit(loaders)

    test_metrics, _, trial_preds = _deep_test_metrics(trainer, loaders, windowed, n_classes)
    if run is not None:
        run.log_metrics(test_metrics)
        run.set_summary({"n_params": n_params})
    (ckpt_dir / "history.json").write_text(json.dumps(state.history, indent=2))
    (ckpt_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    logger.info(
        "%s test accuracy: window=%.4f trial=%.4f",
        kind,
        test_metrics.get("test_accuracy", float("nan")),
        test_metrics.get("test_trial_accuracy", float("nan")),
    )
    return {
        "model": model,
        "trainer": trainer,
        "loaders": loaders,
        "history": state.history,
        "metrics": test_metrics,
        "trial_preds": trial_preds,
        "n_params": n_params,
        "ckpt_dir": ckpt_dir,
    }


def _deep_test_metrics(
    trainer: SupervisedTrainer,
    loaders: dict[str, Any],
    windowed: WindowedDataset,
    n_classes: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Window-level + trial-level test metrics from a single forward pass.

    The test loader is not shuffled, so predictions align row-for-row with the
    test split's ``trial_id`` array, letting us pool windows into trials.
    """
    from neuro_llm_lab.evaluation.metrics import trial_level_metrics

    if "test" not in loaders:
        return {}, {}, (np.array([]), np.array([]))
    preds = trainer.predict(loaders["test"])
    win_metrics = classification_metrics(
        preds["y_true"], preds["y_pred"], preds["proba"], n_classes, prefix="test_"
    )
    test_split = windowed.split("test")
    trial_metrics, y_true_t, y_pred_t = trial_level_metrics(
        preds["proba"], test_split.trial_id, preds["y_true"], n_classes, prefix="test_trial_"
    )
    return {**win_metrics, **trial_metrics}, preds, (y_true_t, y_pred_t)


def stage_pretrain_transformer(
    cfg: Config,
    paths: Paths | None = None,
    run: Any | None = None,
    windowed: WindowedDataset | None = None,
) -> dict[str, Any]:
    paths = paths or make_paths(cfg)
    if windowed is None:
        _, windowed = _ensure_processed(cfg, paths)
    device = resolve_device(cfg.training.device)
    n_classes = len(windowed.classes)
    model = build_deep_model(cfg.model, windowed.n_channels, windowed.window_size, n_classes)
    loaders = make_dataloaders(windowed, cfg.training.batch_size, cfg.training.num_workers)
    ckpt_dir = paths.models / "transformer"
    ssl = SSLTrainer(
        model, cfg.ssl, cfg.training, device, run=run, ckpt_dir=ckpt_dir, seed=cfg.seed
    )
    if run is not None:
        run.log_params({"ssl_objective": cfg.ssl.objective, "mask_ratio": cfg.ssl.mask_ratio})
    last = ssl.fit(loaders)
    return {
        "model": model,
        "pretrained_path": ckpt_dir / "pretrained.pt",
        "ssl_loss": last.get("ssl_loss"),
    }


def stage_finetune_transformer(
    cfg: Config,
    paths: Paths | None = None,
    run: Any | None = None,
    windowed: WindowedDataset | None = None,
    pretrained_path: Path | None = None,
) -> dict[str, Any]:
    paths = paths or make_paths(cfg)
    if windowed is None:
        _, windowed = _ensure_processed(cfg, paths)
    device = resolve_device(cfg.training.device)
    n_classes = len(windowed.classes)
    model = build_deep_model(cfg.model, windowed.n_channels, windowed.window_size, n_classes)

    pretrained_path = pretrained_path or (paths.models / "transformer" / "pretrained.pt")
    if pretrained_path.exists():
        blob = torch.load(pretrained_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(blob["model_state"], strict=False)
        logger.info(
            "Loaded pretrained encoder (%d missing, %d unexpected keys)",
            len(missing),
            len(unexpected),
        )
    else:
        logger.warning("No pretrained checkpoint found; fine-tuning from scratch")

    loaders = make_dataloaders(windowed, cfg.training.batch_size, cfg.training.num_workers)
    class_weights = compute_class_weights(windowed.split("train").y, n_classes)
    ckpt_dir = paths.models / "transformer"
    trainer = SupervisedTrainer(
        model, cfg.training, device, n_classes, class_weights, ckpt_dir=ckpt_dir, run=run
    )
    if run is not None:
        run.log_params({"model": "transformer_finetune", "n_params": count_parameters(model)})
    state = trainer.fit(loaders)
    test_metrics, _, trial_preds = _deep_test_metrics(trainer, loaders, windowed, n_classes)
    if run is not None:
        run.log_metrics(test_metrics)
    (ckpt_dir / "history.json").write_text(json.dumps(state.history, indent=2))
    (ckpt_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    logger.info(
        "Transformer (finetuned) test accuracy: window=%.4f trial=%.4f",
        test_metrics.get("test_accuracy", float("nan")),
        test_metrics.get("test_trial_accuracy", float("nan")),
    )
    return {
        "model": model,
        "trainer": trainer,
        "loaders": loaders,
        "history": state.history,
        "metrics": test_metrics,
        "trial_preds": trial_preds,
        "n_params": count_parameters(model),
        "ckpt_dir": ckpt_dir,
    }


def _model_param_dict(mc) -> dict[str, Any]:
    if mc.kind == "transformer":
        return {
            "d_model": mc.d_model,
            "n_heads": mc.n_heads,
            "n_layers": mc.n_layers,
            "patch_size": mc.patch_size,
            "conv_stem": mc.conv_stem,
            "encoder_type": mc.encoder_type,
            "stochastic_depth": mc.stochastic_depth,
        }
    if mc.kind == "cnn":
        return {"cnn_channels": mc.cnn_channels, "use_lstm": mc.use_lstm}
    return {}


# --------------------------------------------------------------------------- #
# Figures, representation analysis, report
# --------------------------------------------------------------------------- #


def _fold_patches(flat_patches: np.ndarray, n_channels: int, patch_size: int) -> np.ndarray:
    """Fold non-overlapping flat patches ``(N, C*P)`` back to a signal ``(C, N*P)``."""
    n = flat_patches.shape[0]
    p = flat_patches.reshape(n, n_channels, patch_size)  # (N, C, P)
    return p.transpose(1, 0, 2).reshape(n_channels, n * patch_size)


def generate_figures(
    cfg: Config,
    paths: Paths,
    raw: RawDataset,
    processed: RawDataset,
    windowed: WindowedDataset,
    deep_results: dict[str, Any] | None,
    histories: dict[str, list],
    confusions: dict[str, np.ndarray],
    ctx: ReportContext,
) -> None:
    from neuro_llm_lab import viz
    from neuro_llm_lab.models.attention import cls_attention

    fig_dir = paths.reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    classes = raw.classes

    ctx.add_figure(
        "Example synthetic neural trials",
        viz.plot_example_signals(raw.X, raw.y, classes, raw.fs, fig_dir / "example_signals.png"),
        rel_to=paths.reports,
    )
    ctx.add_figure(
        "Spectrogram (one trial, channel 0)",
        viz.plot_spectrogram(raw.X[0, 0], raw.fs, fig_dir / "spectrogram.png"),
        rel_to=paths.reports,
    )
    ctx.add_figure(
        "Average PSD by class (post-filtering) — shows ERD",
        viz.plot_psd_by_class(
            processed.X, processed.y, classes, processed.fs, fig_dir / "psd_by_class.png"
        ),
        rel_to=paths.reports,
    )

    for name, hist in histories.items():
        if hist:
            ctx.add_figure(
                f"Training curves — {name}",
                viz.plot_training_curves(hist, fig_dir / f"training_{name}.png"),
                rel_to=paths.reports,
            )
    for name, cm in confusions.items():
        ctx.add_figure(
            f"Confusion matrix — {name}",
            viz.plot_confusion_matrix(cm, classes, fig_dir / f"confusion_{name}.png"),
            rel_to=paths.reports,
        )

    # Representation + reconstruction + attention from the transformer (if trained).
    if deep_results is not None:
        model = deep_results["model"]
        loaders = deep_results["loaders"]
        device = resolve_device(cfg.training.device)
        preds = deep_results["trainer"].predict(loaders["test"])
        if "embeddings" in preds:
            emb2d = reduce_embeddings(
                preds["embeddings"],
                cfg.evaluation.embedding_method,
                seed=cfg.seed,
                n_neighbors=cfg.evaluation.umap_neighbors,
            )
            ctx.add_figure(
                "Latent embeddings (test windows)",
                viz.plot_embedding(emb2d, preds["y_true"], classes, fig_dir / "embeddings.png"),
                rel_to=paths.reports,
            )

        # masked reconstruction figure
        if (
            getattr(model, "recon_head", None) is not None
            and cfg.model.patch_stride == cfg.model.patch_size
        ):
            xb, _ = next(iter(loaders["test"]))
            xb = xb.to(device)
            mask = torch.zeros(xb.size(0), model.n_patches, dtype=torch.bool, device=device)
            mask[:, ::2] = True  # mask every other patch
            with torch.no_grad():
                recon, target = model.masked_reconstruct(xb, mask)
            recon_np = recon[0].cpu().numpy()
            target_np = target[0].cpu().numpy()
            mask_np = mask[0].cpu().numpy()
            merged = np.where(mask_np[:, None], recon_np, target_np)
            sig_recon = _fold_patches(merged, windowed.n_channels, cfg.model.patch_size)
            sig_orig = _fold_patches(target_np, windowed.n_channels, cfg.model.patch_size)
            ctx.add_figure(
                "Masked reconstruction (original vs. filled)",
                viz.plot_reconstruction(sig_orig, sig_recon, fig_dir / "reconstruction.png"),
                rel_to=paths.reports,
            )
            patch_dim = recon.shape[-1]
            m = mask.cpu().numpy()[:, :, None] & np.ones((1, 1, patch_dim), dtype=bool)
            rec = reconstruction_metrics(recon.cpu().numpy(), target.cpu().numpy(), mask=m)
            ctx.representation.update({f"recon_{k}": v for k, v in rec.items()})

        # attention
        try:
            xb, _ = next(iter(loaders["test"]))
            attn = cls_attention(model, xb[: min(16, xb.size(0))].to(device))
            if attn is not None:
                ctx.add_figure(
                    "Transformer CLS attention over patches",
                    viz.plot_attention(attn.cpu().numpy(), fig_dir / "attention.png"),
                    rel_to=paths.reports,
                )
        except Exception as exc:  # pragma: no cover - interpretability is best-effort
            logger.warning("Attention visualization skipped: %s", exc)


def representation_analysis(cfg: Config, deep_results: dict[str, Any], ctx: ReportContext) -> None:
    """Linear probe + class separability on frozen embeddings."""
    trainer = deep_results["trainer"]
    loaders = deep_results["loaders"]
    if "train" not in loaders or "test" not in loaders:
        return
    train_pred = trainer.predict(loaders["train"])
    test_pred = trainer.predict(loaders["test"])
    if "embeddings" not in train_pred or "embeddings" not in test_pred:
        return
    probe = linear_probe(
        train_pred["embeddings"],
        train_pred["y_true"],
        test_pred["embeddings"],
        test_pred["y_true"],
        max_iter=cfg.evaluation.probe_max_iter,
        seed=cfg.seed,
    )
    sep = class_separability(test_pred["embeddings"], test_pred["y_true"])
    ctx.representation.update(probe)
    ctx.representation.update(sep)
    logger.info(
        "Linear probe accuracy=%.4f | silhouette=%.3f", probe["probe_accuracy"], sep["silhouette"]
    )


def run_full_pipeline(
    cfg: Config, do_pretrain: bool = True, report_fmt: str = "both"
) -> dict[str, Any]:
    """End-to-end: data -> preprocess -> baseline + CNN + (pretrain) finetune -> report."""
    start = time.perf_counter()
    seed_everything(cfg.seed)
    paths = make_paths(cfg)
    device = resolve_device(cfg.training.device)
    hardware = collect_hardware_info(device).to_dict()

    tracker = create_tracker(
        cfg.tracking.backend, paths.runs, cfg.tracking.experiment, cfg.tracking.tags
    )
    run = tracker.start_run(cfg.tracking.run_name, config=cfg.to_dict(), hardware=hardware)

    ctx = ReportContext(config=cfg.to_dict(), hardware=hardware)
    histories: dict[str, list] = {}
    confusions: dict[str, np.ndarray] = {}

    try:
        raw = stage_generate_data(cfg, paths)
        processed, windowed, _ = stage_preprocess(cfg, paths, raw=raw)
        n_classes = len(windowed.classes)
        ctx.dataset = {
            "name": cfg.data.name,
            "fingerprint": dataset_fingerprint(cfg.data),
            "n_trials": raw.n_trials,
            "n_channels": raw.n_channels,
            "n_samples": raw.n_samples,
            "sampling_rate_hz": raw.fs,
            "classes": raw.classes,
            "n_windows": windowed.n_windows,
            "window_size": windowed.window_size,
            "artifact_trial_pct": round(100 * float(raw.metadata.has_artifact.mean()), 1),
            "mean_snr_db": round(float(raw.metadata.snr_db.mean()), 2),
        }

        # 1) classical baseline (already trial-level: one feature vector per trial)
        bl = stage_train_baseline(cfg, paths, run=run)
        ctx.add_result(f"baseline ({cfg.model.baseline_algo})", _headline_metrics(bl["metrics"]))
        confusions["baseline"] = confusion(bl["y_true"], bl["y_pred"], n_classes)

        # 2) CNN baseline (deep models are scored at the trial level via pooling)
        cnn = stage_train_deep(cfg, "cnn", paths, run=run, windowed=windowed)
        ctx.add_result("cnn", _headline_metrics(cnn["metrics"]), params=cnn["n_params"])
        histories["cnn"] = cnn["history"]
        confusions["cnn"] = confusion(cnn["trial_preds"][0], cnn["trial_preds"][1], n_classes)

        # 3) transformer (optional SSL pretrain) + finetune
        if do_pretrain:
            pre = stage_pretrain_transformer(cfg, paths, run=run, windowed=windowed)
            ctx.ssl = {"objective": cfg.ssl.objective, "final_ssl_loss": pre.get("ssl_loss")}
            tf = stage_finetune_transformer(
                cfg, paths, run=run, windowed=windowed, pretrained_path=pre["pretrained_path"]
            )
            label = "transformer (pretrain+finetune)"
        else:
            tf = stage_train_deep(cfg, "transformer", paths, run=run, windowed=windowed)
            label = "transformer (supervised)"
        ctx.add_result(label, _headline_metrics(tf["metrics"]), params=tf["n_params"])
        histories["transformer"] = tf["history"]
        confusions["transformer"] = confusion(tf["trial_preds"][0], tf["trial_preds"][1], n_classes)

        # 4) representation analysis + figures
        representation_analysis(cfg, tf, ctx)
        if cfg.evaluation.make_figures:
            generate_figures(cfg, paths, raw, processed, windowed, tf, histories, confusions, ctx)

        ctx.runtime_sec = time.perf_counter() - start
        written = generate_report(ctx, paths.reports, fmt=report_fmt)
        for p in written.values():
            run.log_artifact(p)
        for fig in (paths.reports / "figures").glob("*.png"):
            run.log_artifact(fig, subdir="figures")
        run.set_summary({"best_test_accuracy": _best_accuracy(ctx)})
    finally:
        run.finish()

    return {
        "paths": paths,
        "report": paths.reports / "report.md",
        "context": ctx,
        "run_dir": run.run_dir,
    }


def _best_accuracy(ctx: ReportContext) -> float:
    best = 0.0
    for r in ctx.results:
        acc = r["metrics"].get("accuracy")
        if acc is not None:
            best = max(best, float(acc))
    return best


def _headline_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Promote trial-level metrics to the headline for an apples-to-apples table.

    The classical baseline is trial-level by construction; deep models are pooled
    to the trial level. We surface a single ``accuracy`` / ``f1_macro`` column
    (trial-level for every model) and keep the raw window-level number alongside
    for transparency.
    """
    out: dict[str, float] = {}
    if "test_trial_accuracy" in metrics:  # deep model with pooled trials
        out["accuracy"] = metrics["test_trial_accuracy"]
        if "test_trial_f1_macro" in metrics:
            out["f1_macro"] = metrics["test_trial_f1_macro"]
        if "test_trial_roc_auc_ovr" in metrics:
            out["roc_auc_ovr"] = metrics["test_trial_roc_auc_ovr"]
        if "test_accuracy" in metrics:
            out["window_accuracy"] = metrics["test_accuracy"]
    else:  # classical baseline (trial-level)
        if "test_accuracy" in metrics:
            out["accuracy"] = metrics["test_accuracy"]
        if "test_f1_macro" in metrics:
            out["f1_macro"] = metrics["test_f1_macro"]
        if "test_roc_auc_ovr" in metrics:
            out["roc_auc_ovr"] = metrics["test_roc_auc_ovr"]
    return out
