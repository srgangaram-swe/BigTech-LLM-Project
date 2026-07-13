# SynaptiCast

**Closed-Loop Neural Telemetry, Decoding & Forecasting**

[![CI](https://github.com/srgangaram-swe/SynaptiCast/actions/workflows/ci.yml/badge.svg)](https://github.com/srgangaram-swe/SynaptiCast/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11–3.13-3776ab)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Style: Ruff](https://img.shields.io/badge/style-Ruff-d7ff64)](pyproject.toml)

SynaptiCast is an evidence-first research and engineering platform for neural
signal processing, deep sequence models, probabilistic forecasting, statistical
validation, and closed-loop BCI systems design. Its primary benchmark asks three
falsifiable questions on simulated cortical field-potential telemetry:

1. Can an independent receiver decode the post-command neural response?
2. Can a causal model forecast what the signal will do next from strictly past
   context and an issued command?
3. Does the generated response preserve enough structure for the independent
   receiver to recover the intended command?

The answer is measured with subject-disjoint splits, honest baselines,
validation-only calibration, subject-clustered confidence intervals, corruption
stress tests, and latency budgets—not a single favorable accuracy number.

> This repository is a software and in-silico research benchmark. It does not
> demonstrate clinical efficacy, safe stimulation, implanted-device performance,
> or biological comprehension.

## Held-out-subject evidence

The tracked run uses [`configs/telemetry.yaml`](configs/telemetry.yaml), seed
`2026`, 480 trials, 15 simulated subjects, and three completely held-out test
subjects. Full evidence: [`reports/telemetry/report.md`](reports/telemetry/report.md).

| question | result | context |
|---|---:|---|
| Future signal forecast | **0.708 skill** | vs. sample-and-hold persistence |
| Forecast RMSE | **0.595** | command mean 0.740; ridge 0.791 |
| Forecast R² / correlation | **0.348 / 0.590** | strictly future samples |
| Nominal 90% interval coverage | **0.921** | validation-calibrated uncertainty |
| Observed-response decoding | **0.844** | logistic feature baseline wins at 0.938 |
| In-silico round-trip consistency | **0.927** | not biological understanding |
| Spectral fidelity / coherence | **0.400 / 0.493** | 1–40 Hz evaluation band |
| Warm single-trial CPU latency | **0.362 ms p95** | Apple Silicon CPU run |

The neural forecaster improves MSE over both the command-conditional mean and
ridge baselines. The transparent response decoder outperforms the neural response
head in this run; the report keeps that regression visible and machine-readable.

![Held-out neural forecast with calibrated uncertainty](reports/telemetry/figures/forecast_fan.png)

![Observed-response and round-trip command confusion](reports/telemetry/figures/command_confusions.png)

![Robustness to simulated channel and packet loss](reports/telemetry/figures/corruption_robustness.png)

![Subject-clustered confidence intervals](reports/telemetry/figures/headline_intervals.png)

## What is implemented

- A deterministic, command-aligned cortical field-potential simulator with
  phase-continuous context/future signals, time-varying mu/beta modulation,
  evoked transients, subject/session drift, correlated 1/f noise, artifacts,
  packet loss, and captured ground truth.
- Subject-level train/validation/test isolation before training or windowing.
- `NeuralTelemetryCodec`: a channel-aware multi-task model with a full-context
  phase forecaster, command-conditioned nonlinear residual, heteroscedastic
  uncertainty, future-only response decoder, and semantic round-trip loss.
- Persistence, command-mean, ridge, and multinomial logistic baselines trained
  on the identical split contract.
- Forecast, spectral, calibration, selective-risk, bootstrap, robustness, and
  latency evaluation with eleven deterministic publication-grade figures.
- A legacy offline neural decoding lab with signal filtering, handcrafted
  features, CNN/CNN-LSTM, transformers, masked/contrastive pretraining,
  experiment tracking, reports, and benchmark automation.
- A corrected causal next-patch objective: future attention, centered-convolution
  leakage, and overlapping-patch leakage are explicitly prevented and tested.
- Typed YAML configuration, Typer CLI, PyTorch, scikit-learn, Ruff, mypy,
  pytest, branch-aware coverage, wheel validation, Docker, and GitHub Actions.

## Architecture

```mermaid
flowchart LR
    A[Pre-command telemetry] --> C[Channel-aware context encoder]
    B[Randomized command] --> D[Command embedding]
    C --> E[Phase continuation + nonlinear residual]
    D --> E
    E --> F[Future mean + variance]
    F --> G[Independent response decoder]
    H[Observed future response] --> G
    G --> I[Decode + round-trip metrics]
    F --> J[Forecast + spectral + interval metrics]
    I --> K[Calibration + subject bootstrap]
    J --> K
    K --> L[JSON / CSV / 11 figures / report]
```

The forecaster never receives a future target. The response decoder never
receives context, command, subject, or session metadata. Details and trust
boundaries are in [`docs/architecture.md`](docs/architecture.md).

## Quickstart

```bash
git clone https://github.com/srgangaram-swe/SynaptiCast.git
cd SynaptiCast
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the causal telemetry benchmark:

```bash
synapticast run-telemetry --config configs/telemetry.yaml
```

Run the tiny integration benchmark or the legacy end-to-end decoding pipeline:

```bash
synapticast run-telemetry --config configs/telemetry_smoke.yaml
synapticast run-full-pipeline --config configs/smoke.yaml
```

Validate the engineering contract:

```bash
make lint
make typecheck
make cov
python -m build
python -m twine check dist/*
```

## Evidence map

- [`reports/telemetry/report.md`](reports/telemetry/report.md): interpretation,
  baseline tables, limitations, and every figure.
- [`reports/telemetry/summary.json`](reports/telemetry/summary.json): complete
  config, split subjects, metrics, confidence intervals, robustness, latency,
  and environment.
- [`reports/telemetry/benchmark.csv`](reports/telemetry/benchmark.csv): tidy
  metric rows for downstream analysis.
- [`docs/telemetry_benchmark.md`](docs/telemetry_benchmark.md): protocol and
  reproduction contract.
- [`docs/model_card.md`](docs/model_card.md) and
  [`docs/dataset_card.md`](docs/dataset_card.md): intended use, failure modes,
  governance, and real-data gaps.

## Roadmap

The [roadmap](ROADMAP.md) is backed by six dated GitHub milestones and 39
assigned work items. It progresses from this causal telemetry sprint to public
electrophysiology and cross-subject generalization, BIDS/OpenNeuro neuroimaging,
a typed full-stack BCI control plane, an RTOS-grade `NeuroRT` edge runtime, and a
reproducible safety-reviewed v1.0. Calling the runtime an “OS” is intentionally
deferred until its scheduling, driver, fault-containment, and verification
contracts justify the term.

## License and citation

MIT licensed. Citation metadata are in [`CITATION.cff`](CITATION.cff).
