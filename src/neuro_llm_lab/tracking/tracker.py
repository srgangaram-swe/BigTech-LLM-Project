"""Lightweight, dependency-free experiment tracking.

The default ``local`` backend writes a self-contained run directory:

    runs/<experiment>/<run_id>/
        meta.json        # run metadata (config, hardware, git, timing)
        params.json      # flat hyperparameters
        metrics.jsonl    # one JSON object per logged step (append-only)
        summary.json     # final scalar metrics
        artifacts/       # copied checkpoints, figures, reports

Optional ``mlflow`` and ``wandb`` backends mirror the same API and are only
imported when selected, so they remain soft dependencies.

The tracker doubles as a context manager::

    with create_tracker(cfg).start_run() as run:
        run.log_params({...})
        run.log_metrics({"val_f1": 0.9}, step=3)
        run.log_artifact("models/best.pt")
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # pragma: no cover - git may be absent
        return None


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _flatten(d: dict[str, Any], parent: str = "", sep: str = ".") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{parent}{sep}{k}" if parent else str(k)
        if isinstance(v, dict):
            items.update(_flatten(v, key, sep))
        else:
            items[key] = v
    return items


class RunHandle:
    """A single experiment run. Returned by :meth:`ExperimentTracker.start_run`."""

    def __init__(self, tracker: ExperimentTracker, run_dir: Path, run_id: str, run_name: str):
        self.tracker = tracker
        self.run_dir = run_dir
        self.run_id = run_id
        self.run_name = run_name
        self.artifacts_dir = run_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_fp = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._summary: dict[str, Any] = {}
        self._start = time.perf_counter()

    # -- logging API ----------------------------------------------------- #
    def log_params(self, params: dict[str, Any]) -> None:
        flat = _flatten(params)
        path = self.run_dir / "params.json"
        existing = json.loads(path.read_text()) if path.exists() else {}
        existing.update({k: _jsonable(v) for k, v in flat.items()})
        path.write_text(json.dumps(existing, indent=2))
        self.tracker._backend_log_params(self, flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        record = {"step": step, "time": _utcnow(), **{k: _jsonable(v) for k, v in metrics.items()}}
        self._metrics_fp.write(json.dumps(record) + "\n")
        self._metrics_fp.flush()
        self._summary.update(metrics)
        self.tracker._backend_log_metrics(self, metrics, step)

    def set_summary(self, metrics: dict[str, Any]) -> None:
        self._summary.update(metrics)

    def log_artifact(self, path: str | Path, subdir: str | None = None) -> Path:
        src = Path(path)
        if not src.exists():
            logger.warning("Artifact does not exist, skipping: %s", src)
            return src
        dst_dir = self.artifacts_dir / subdir if subdir else self.artifacts_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        self.tracker._backend_log_artifact(self, src, subdir)
        return dst

    def log_dict(self, obj: dict[str, Any], filename: str) -> Path:
        dst = self.artifacts_dir / filename
        dst.write_text(json.dumps(_jsonable(obj), indent=2))
        return dst

    # -- lifecycle ------------------------------------------------------- #
    def finish(self, status: str = "FINISHED") -> None:
        runtime = time.perf_counter() - self._start
        self._summary["_runtime_sec"] = round(runtime, 3)
        self._summary["_status"] = status
        (self.run_dir / "summary.json").write_text(
            json.dumps({k: _jsonable(v) for k, v in self._summary.items()}, indent=2)
        )
        self._metrics_fp.close()
        self.tracker._backend_finish(self, status)
        logger.info(
            "Run '%s' finished (%s) in %.1fs -> %s", self.run_name, status, runtime, self.run_dir
        )

    def __enter__(self) -> RunHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish("FAILED" if exc_type else "FINISHED")


class ExperimentTracker:
    """Local JSON tracker; subclassed for MLflow / W&B."""

    backend = "local"

    def __init__(self, runs_dir: Path, experiment: str, tags: dict[str, str] | None = None):
        self.runs_root = Path(runs_dir)
        self.experiment = experiment
        self.tags = tags or {}

    def start_run(
        self,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        hardware: dict[str, Any] | None = None,
    ) -> RunHandle:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run_name = run_name or run_id
        run_dir = self.runs_root / self.experiment / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_id,
            "run_name": run_name,
            "experiment": self.experiment,
            "backend": self.backend,
            "created": _utcnow(),
            "host": socket.gethostname(),
            "git_sha": _git_sha(),
            "tags": self.tags,
            "config": config or {},
            "hardware": hardware or {},
        }
        (run_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2))
        handle = RunHandle(self, run_dir, run_id, run_name)
        self._backend_start(handle, meta)
        logger.info("Started run '%s' [%s] -> %s", run_name, self.backend, run_dir)
        return handle

    # -- backend hooks (overridden by subclasses) ------------------------ #
    def _backend_start(self, handle: RunHandle, meta: dict[str, Any]) -> None: ...
    def _backend_log_params(self, handle: RunHandle, params: dict[str, Any]) -> None: ...
    def _backend_log_metrics(self, handle: RunHandle, metrics: dict[str, float], step) -> None: ...
    def _backend_log_artifact(self, handle: RunHandle, path: Path, subdir) -> None: ...
    def _backend_finish(self, handle: RunHandle, status: str) -> None: ...


class MLflowTracker(ExperimentTracker):  # pragma: no cover - optional dependency
    backend = "mlflow"

    def __init__(self, runs_dir: Path, experiment: str, tags: dict[str, str] | None = None):
        super().__init__(runs_dir, experiment, tags)
        import mlflow

        self._mlflow = mlflow
        mlflow.set_experiment(experiment)
        self._active = None

    def _backend_start(self, handle, meta):
        self._active = self._mlflow.start_run(run_name=handle.run_name)
        self._mlflow.set_tags(self.tags)

    def _backend_log_params(self, handle, params):
        self._mlflow.log_params({k: str(v) for k, v in params.items()})

    def _backend_log_metrics(self, handle, metrics, step):
        self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def _backend_log_artifact(self, handle, path, subdir):
        self._mlflow.log_artifact(str(path), artifact_path=subdir)

    def _backend_finish(self, handle, status):
        self._mlflow.end_run(status=status)


class WandbTracker(ExperimentTracker):  # pragma: no cover - optional dependency
    backend = "wandb"

    def __init__(self, runs_dir: Path, experiment: str, tags: dict[str, str] | None = None):
        super().__init__(runs_dir, experiment, tags)
        import wandb

        self._wandb = wandb
        self._run = None

    def _backend_start(self, handle, meta):
        self._run = self._wandb.init(
            project=self.experiment,
            name=handle.run_name,
            config=meta.get("config", {}),
            tags=list(self.tags),
        )

    def _backend_log_metrics(self, handle, metrics, step):
        self._wandb.log({k: float(v) for k, v in metrics.items()}, step=step)

    def _backend_log_artifact(self, handle, path, subdir):
        self._wandb.save(str(path))

    def _backend_finish(self, handle, status):
        if self._run is not None:
            self._run.finish()


def create_tracker(
    backend: str,
    runs_dir: str | Path,
    experiment: str,
    tags: dict[str, str] | None = None,
) -> ExperimentTracker:
    """Factory that returns the requested tracker, falling back to local."""
    backend = (backend or "local").lower()
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if backend == "mlflow":
        try:
            return MLflowTracker(runs_dir, experiment, tags)
        except Exception as exc:  # pragma: no cover
            logger.warning("MLflow unavailable (%s); using local tracker", exc)
    elif backend == "wandb":
        try:
            return WandbTracker(runs_dir, experiment, tags)
        except Exception as exc:  # pragma: no cover
            logger.warning("W&B unavailable (%s); using local tracker", exc)
    return ExperimentTracker(runs_dir, experiment, tags)


def _jsonable(obj: Any) -> Any:
    """Coerce numpy / path / tuple types into JSON-serializable values."""
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj
