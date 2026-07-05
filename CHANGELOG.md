# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **dorkLLM upgrade path** with a larger scale-up config, a gated transformer
  encoder (RMSNorm, SwiGLU, stochastic depth), and a local Matrix-rain chat UI
  over repo docs/reports.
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
- README rewritten with badges, a headline results table, and embedded figures.

## [0.1.0] - 2026-06-27

### Added
- Initial release: synthetic neural data generation, signal-processing toolbox,
  classical / CNN-LSTM / transformer models, self-supervised pretraining
  (masked / contrastive / next-window), a PyTorch training stack, evaluation and
  representation analysis, experiment tracking, visualization, report
  generation, a Typer CLI, tests, docs, Docker, and CI.
