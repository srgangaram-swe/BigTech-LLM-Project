# Architecture

`neuro-llm-research-lab` is organized as a small research platform rather than a notebook. The core package lives under `src/neuro_llm_lab` and separates configuration, data, signal processing, models, training, evaluation, visualization, tracking, reports, and CLI orchestration.

## Design principles

- Keep each stage callable independently from the CLI and from Python.
- Persist intermediate artifacts so data generation, preprocessing, training, and reporting can be rerun separately.
- Use dataclass-backed YAML configuration instead of hardcoded parameters.
- Make CPU the default path while allowing CUDA/MPS acceleration.
- Keep generated data and checkpoints out of Git.

## Main flow

1. `Config.load` reads YAML and applies dotted overrides.
2. `stage_generate_data` creates synthetic trial data and metadata.
3. `stage_preprocess` filters, normalizes, windows, and persists arrays.
4. `stage_train_baseline`, `stage_train_deep`, `stage_pretrain_transformer`, and `stage_finetune_transformer` train models.
5. `representation_analysis` runs linear probes and class separability metrics.
6. `generate_figures` and `generate_report` write reproducible outputs.
7. `ExperimentTracker` stores run metadata, metrics, summaries, and artifacts locally, with optional MLflow/W&B extensions.

## Extension points

- Add a new dataset by returning the `RawDataset` container.
- Add a model through `models/factory.py`.
- Add a metric under `evaluation/metrics.py` or `evaluation/probe.py`.
- Add a new training objective in `training/ssl.py`.
- Add a tracking backend under `tracking/tracker.py`.
