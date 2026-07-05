#!/usr/bin/env python
"""Run a reproducible transformer SSL benchmark sweep.

The sweep compares a supervised transformer trained from scratch against
pretrain-then-finetune variants for each SSL objective. It writes machine-readable
tables plus a small Markdown report and figure under the requested output
directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuro_llm_lab.config import Config
from neuro_llm_lab.pipeline import run_full_pipeline

DEFAULT_OBJECTIVES = ("masked", "contrastive", "next_window")


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = Config.load(args.config, args.set)
    seeds = _parse_seeds(args.seeds, base_cfg.seed)
    objectives = args.objective or list(DEFAULT_OBJECTIVES)
    variants: list[tuple[str, str | None]] = [("scratch", None)] + [
        (f"pretrained_{objective}", objective) for objective in objectives
    ]
    if args.max_runs:
        variants = variants[: args.max_runs]

    rows: list[dict[str, Any]] = []
    total = len(seeds) * len(variants)
    run_idx = 0
    for seed in seeds:
        for variant_name, objective in variants:
            run_idx += 1
            slug = _slug(f"{args.name_prefix}_{variant_name}_seed{seed}")
            print(f"[{run_idx}/{total}] running {slug}")
            overrides = list(args.set or [])
            overrides.extend(
                [
                    f"seed={seed}",
                    f"data.seed={seed}",
                    f"data.name={slug}",
                    f"tracking.experiment={base_cfg.tracking.experiment}-benchmarks",
                    f"tracking.run_name={slug}",
                ]
            )
            if objective is not None:
                overrides.append(f"ssl.objective={objective}")
            cfg = Config.load(args.config, overrides)
            result = run_full_pipeline(
                cfg,
                do_pretrain=objective is not None,
                report_fmt="both" if args.html else "md",
            )
            rows.append(_row_from_context(result["context"], variant_name, objective, seed, result))

    _write_outputs(rows, out_dir, args)
    print(f"benchmark report -> {out_dir / 'benchmark_results.md'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/example.yaml", help="Base YAML config.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Dotted config override, e.g. training.epochs=4. Repeatable.",
    )
    parser.add_argument("--output", default="reports/benchmark_sweep", help="Output directory.")
    parser.add_argument(
        "--objective",
        action="append",
        choices=DEFAULT_OBJECTIVES,
        default=None,
        help="SSL objective to benchmark. Repeatable.",
    )
    parser.add_argument(
        "--seeds", default=None, help="Comma-separated seeds. Default: config seed."
    )
    parser.add_argument(
        "--name-prefix", default="benchmark", help="Prefix for generated data/report dirs."
    )
    parser.add_argument(
        "--max-runs", type=int, default=0, help="Optional cap for quick local checks."
    )
    parser.add_argument("--html", action="store_true", help="Also emit per-run HTML reports.")
    return parser.parse_args()


def _parse_seeds(text: str | None, default: int) -> list[int]:
    if not text:
        return [default]
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_").lower()


def _metrics_for(ctx: Any, prefix: str) -> dict[str, float]:
    for result in ctx.results:
        if result["name"].startswith(prefix):
            return result["metrics"]
    return {}


def _row_from_context(
    ctx: Any,
    variant_name: str,
    objective: str | None,
    seed: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    baseline = _metrics_for(ctx, "baseline")
    cnn = _metrics_for(ctx, "cnn")
    transformer = next(
        (r["metrics"] for r in ctx.results if r["name"].startswith("transformer")),
        {},
    )
    return {
        "variant": variant_name,
        "pretrained": objective is not None,
        "ssl_objective": objective or "none",
        "seed": seed,
        "dataset": ctx.dataset.get("name"),
        "runtime_sec": round(float(ctx.runtime_sec or 0.0), 3),
        "baseline_accuracy": baseline.get("accuracy"),
        "cnn_accuracy": cnn.get("accuracy"),
        "transformer_accuracy": transformer.get("accuracy"),
        "transformer_f1_macro": transformer.get("f1_macro"),
        "transformer_window_accuracy": transformer.get("window_accuracy"),
        "probe_accuracy": ctx.representation.get("probe_accuracy"),
        "ssl_loss": ctx.ssl.get("final_ssl_loss"),
        "report": str(result["report"]),
    }


def _write_outputs(rows: list[dict[str, Any]], out_dir: Path, args: argparse.Namespace) -> None:
    json_path = out_dir / "summary.json"
    csv_path = out_dir / "summary.csv"
    fig_path = out_dir / "figures" / "transformer_accuracy.png"
    md_path = out_dir / "benchmark_results.md"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps({"runs": rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    _plot(rows, fig_path)
    md_path.write_text(_markdown(rows, args, fig_path.relative_to(out_dir)), encoding="utf-8")


def _plot(rows: list[dict[str, Any]], path: Path) -> None:
    labels = [str(r["variant"]).replace("pretrained_", "") for r in rows]
    values = [float(r["transformer_accuracy"] or 0.0) for r in rows]
    colors = ["#4c78a8" if r["pretrained"] else "#f58518" for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("trial-level test accuracy")
    ax.set_ylim(0, max(1.0, max(values, default=0.0) + 0.05))
    ax.set_title("Transformer benchmark: scratch vs SSL pretraining")
    ax.grid(axis="y", alpha=0.25)
    for tick in ax.get_xticklabels():
        tick.set_rotation(20)
        tick.set_ha("right")
    for i, value in enumerate(values):
        ax.text(i, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "-"
    return str(value)


def _markdown(rows: list[dict[str, Any]], args: argparse.Namespace, fig_rel: Path) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Benchmark Sweep Results",
        "",
        f"Generated: {generated}",
        "",
        "## Command",
        "",
        "```bash",
        "python scripts/run_benchmarks.py " f"--config {args.config} --output {args.output}",
        "```",
        "",
        "## Summary",
        "",
        "| variant | pretrained | ssl objective | seed | transformer accuracy | "
        "window accuracy | f1 macro | probe accuracy | ssl loss | runtime sec |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {pretrained} | {ssl_objective} | {seed} | "
            "{transformer_accuracy} | {transformer_window_accuracy} | "
            "{transformer_f1_macro} | {probe_accuracy} | {ssl_loss} | {runtime_sec} |".format(
                **{k: _fmt(v) for k, v in row.items()}
            )
        )
    lines.extend(
        [
            "",
            f"![Transformer benchmark accuracy]({fig_rel.as_posix()})",
            "",
            "## Notes",
            "",
            "- Accuracy is trial-level: deep model window probabilities are averaged per trial.",
            "- The classical baseline is already trial-level, so the table is apples-to-apples.",
            "- Use multiple seeds for publishable claims; a single seed is a smoke benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
