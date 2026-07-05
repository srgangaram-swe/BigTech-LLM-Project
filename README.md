# neuro-llm-research-lab

[![CI](https://github.com/srgangaram-swe/BigTech-LLM-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/srgangaram-swe/BigTech-LLM-Project/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](pyproject.toml)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-d7ff64.svg)](pyproject.toml)

`neuro-llm-research-lab` is a production-style ML research platform for
BCI-style neural time-series and transformer/LLM-style representation learning.
It generates reproducible synthetic motor-intent data, preprocesses neural
signals, trains classical/CNN/transformer decoders, runs self-supervised
pretraining objectives, evaluates embeddings, and emits publication-ready
reports with real figures.

The default path is laptop-friendly and CPU/MPS-friendly. No private neural data
or cloud compute is required.

## Contents

- [Results](#results)
- [Quickstart](#quickstart)
- [Why It Matters](#why-it-matters)
- [Architecture](#architecture)
- [Benchmark Sweeps](#benchmark-sweeps)
- [dorkLLM Web App](#dorkllm-web-app)
- [Repository Map](#repository-map)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Results

The tracked example report was generated from `configs/example.yaml` with
`data.name=example`, seed `1337`, and Apple MPS acceleration. Headline metrics
are trial-level: deep model window probabilities are pooled per trial before
scoring, matching the classical baseline's one-prediction-per-trial evaluation.

| model | params | trial accuracy | macro F1 | ROC-AUC OvR | window accuracy |
|---|---:|---:|---:|---:|---:|
| baseline (random forest) | - | 1.0000 | 1.0000 | 0.9995 | - |
| CNN-LSTM | 336,900 | 0.8169 | 0.8005 | 0.9739 | 0.7183 |
| transformer (masked pretrain + finetune) | 886,148 | 0.7465 | 0.7442 | 0.9359 | 0.6237 |

Full report: [reports/example/report.md](reports/example/report.md)

![Average PSD by class](reports/example/figures/psd_by_class.png)

![Transformer confusion matrix](reports/example/figures/confusion_transformer.png)

![Transformer benchmark sweep](reports/example/benchmark_sweep/figures/transformer_accuracy.png)

Single-seed transformer SSL sweep:

| variant | trial accuracy | window accuracy | macro F1 | probe accuracy |
|---|---:|---:|---:|---:|
| supervised from scratch | 0.7606 | 0.6398 | 0.7439 | 0.6419 |
| masked pretraining | 0.7465 | 0.6237 | 0.7442 | 0.6197 |
| contrastive pretraining | 0.7746 | 0.6197 | 0.7718 | 0.6137 |
| next-window pretraining | 0.8592 | 0.6539 | 0.8559 | 0.6338 |

Sweep report: [reports/example/benchmark_sweep/benchmark_results.md](reports/example/benchmark_sweep/benchmark_results.md)

## Quickstart

```bash
git clone https://github.com/srgangaram-swe/BigTech-LLM-Project.git
cd BigTech-LLM-Project
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install -e ".[dev]"
```

Run the tiny smoke pipeline:

```bash
neuro-llm-lab run-full-pipeline --config configs/smoke.yaml
```

Run the full example pipeline:

```bash
neuro-llm-lab run-full-pipeline --config configs/example.yaml --set data.name=example
```

Run individual stages:

```bash
neuro-llm-lab generate-data --config configs/example.yaml
neuro-llm-lab preprocess-data --config configs/example.yaml
neuro-llm-lab train-baseline --config configs/example.yaml
neuro-llm-lab train-cnn --config configs/example.yaml
neuro-llm-lab pretrain-transformer --config configs/example.yaml
neuro-llm-lab finetune-transformer --config configs/example.yaml
neuro-llm-lab generate-report --config configs/example.yaml
```

Notebook walkthrough: [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb)

## Why It Matters

BCI teams need engineers who can move from raw multichannel signals to reliable
decoders, reports, and reproducible experiments. AI lab teams need engineers who
can build clean PyTorch systems, pretrain sequence models, evaluate
representations, and make experiments repeatable.

This repository demonstrates both:

- Synthetic neural data with ERD motor-intent structure, artifacts, line noise,
  subject/session metadata, and deterministic splits.
- Signal processing utilities for notch/bandpass filtering, spectra, band power,
  rolling features, normalization, artifact masks, and windowing.
- Classical feature baselines, CNN/CNN-LSTM decoders, and a patchified
  time-series transformer.
- LLM-inspired SSL objectives: masked reconstruction, contrastive learning, and
  next-window prediction.
- YAML configs, seeds, checkpointing, schedulers, early stopping, local tracking,
  figures, reports, CI, Docker, community docs, and benchmark automation.

## Architecture

```mermaid
flowchart LR
    A[configs/*.yaml] --> B[Typer CLI / pipeline]
    B --> C[Synthetic neural trials]
    C --> D[Preprocess + window]
    D --> E1[Trial features]
    D --> E2[Window datasets]
    E1 --> F1[Classical baseline]
    E2 --> F2[CNN / CNN-LSTM]
    E2 --> F3[Transformer encoder]
    F3 --> G[SSL pretraining]
    G --> H[Fine-tuning]
    F1 --> I[Trial-level evaluation]
    F2 --> I
    H --> I
    I --> J[Figures + Markdown/HTML report]
    I --> K[Local tracking]
```

## Benchmark Sweeps

```bash
python scripts/run_benchmarks.py \
  --config configs/example.yaml \
  --output reports/example/benchmark_sweep \
  --name-prefix example_benchmark
```

The sweep writes `summary.json`, `summary.csv`, a Markdown report, and a figure.
It compares supervised training from scratch against masked, contrastive, and
next-window pretraining. See [docs/benchmark_sweeps.md](docs/benchmark_sweeps.md).

## dorkLLM Web App

Run the local chat UI:

```bash
neuro-llm-lab serve-dorkllm --root . --port 8787
```

Then open `http://127.0.0.1:8787`.

The app serves a purple Matrix-rain chat surface backed by a local RAG assistant
over this repo's docs, configs, and reports. It can answer questions about the
benchmark sweep, scale-up plan, architecture, and generated reports with local
citations. The stronger research path is captured in `configs/dorkllm.yaml`,
which scales data and uses a gated transformer with RMSNorm, SwiGLU, stochastic
depth, and next-window pretraining.

## Repository Map

```text
src/neuro_llm_lab/      Python package
configs/                CPU/MPS-friendly YAML configs
docs/                   Architecture, cards, benchmark, and positioning docs
notebooks/              Quickstart notebook
scripts/                Smoke, benchmark, and GitHub issue scripts
tests/                  Unit and smoke tests
reports/example/        Tracked example benchmark report and figures
reports/smoke/          Tracked tiny smoke report
.github/                CI, issue templates, PR template, Dependabot
```

Generated data, checkpoints, and run logs are ignored by Git. Recreate them with
the CLI when needed.

## Documentation

- [Architecture](docs/architecture.md)
- [Data generation](docs/data_generation.md)
- [Dataset card](docs/dataset_card.md)
- [Model card](docs/model_card.md)
- [Signal processing](docs/signal_processing.md)
- [Modeling](docs/modeling.md)
- [Transformer pretraining](docs/transformer_pretraining.md)
- [Evaluation](docs/evaluation.md)
- [Benchmark sweeps](docs/benchmark_sweeps.md)
- [dorkLLM upgrade](docs/dorkllm.md)
- [Resume positioning](docs/resume_positioning.md)
- [Neuralink/BCI positioning](docs/neuralink_positioning.md)
- [LLM engineering positioning](docs/llm_engineering_positioning.md)

## Limitations

- The default dataset is synthetic. The repo validates engineering systems, not
  real-world clinical or assistive-device performance.
- The baseline is intentionally strong because ERD band-power structure is
  interpretable through handcrafted features.
- Cross-subject holdout, calibration, confidence intervals, public BCI adapters,
  and streaming latency benchmarks are planned work.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the live technical roadmap and
`scripts/create_github_issues.sh` for bootstrapping the issue backlog with
GitHub CLI.
