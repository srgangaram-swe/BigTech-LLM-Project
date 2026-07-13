# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **SynaptiCast telemetry benchmark**: a deterministic, subject-disjoint
  simulator for command-conditioned cortical field potentials, plus an
  independent future-only response decoder and probabilistic future codec.
- **Telemetry evidence suite** covering explicit forecast baselines, Gaussian
  uncertainty, spectral fidelity, response/round-trip calibration,
  subject-cluster confidence intervals, selective risk, sequential latency,
  simulated corruption robustness, and publication-grade figures.
- **Telemetry model/data cards and benchmark protocol** with intended use,
  governance, failure modes, reproducibility boundaries, and real-data gaps.
- **Trial-level evaluation** via softmax pooling of window predictions, making
  the deep decoders directly comparable to the trial-level classical baseline
  and matching how a real BCI makes per-trial decisions.
- **Realistic difficulty knobs** in the synthetic generator: per-trial ERD
  pattern jitter (`pattern_jitter`) and per-subject channel-gain heterogeneity
  (`subject_gain_std`, `n_subjects`) to model non-stationarity and cross-subject
  variability.
- **Benchmark sweep** (`scripts/run_benchmarks.py`) comparing training from
  scratch against masked, contrastive, and next-window self-supervised
  pretraining, with a results table and figure.
- **Model card** and **dataset card** documenting intended use, metrics, and
  limitations.
- **Quickstart notebook** and a full **GitHub community layer** (issue/PR
  templates, `CONTRIBUTING`, `CODE_OF_CONDUCT`, `SECURITY`, `CITATION.cff`,
  `ROADMAP`, Dependabot).

### Changed
- Project rebranded as **SynaptiCast — Closed-Loop Neural Telemetry, Decoding &
  Forecasting**, with a six-sprint evidence roadmap linked to GitHub issues
  #5–#43.
- Next-patch transformer pretraining now uses a causal attention mask and
  one-step-shifted targets. Pre-fix next-window results are historical and are
  not valid forecasting evidence.
- The earlier single-seed offline benchmark remains available for historical
  comparison but is no longer a headline telemetry result.
- README rewritten with badges, a headline results table, and embedded figures.

## [0.1.0] - 2026-06-27

### Added
- Initial release: synthetic neural data generation, signal-processing toolbox,
  classical / CNN-LSTM / transformer models, self-supervised pretraining
  (masked / contrastive / next-window), a PyTorch training stack, evaluation and
  representation analysis, experiment tracking, visualization, report
  generation, a Typer CLI, tests, docs, Docker, and CI.
