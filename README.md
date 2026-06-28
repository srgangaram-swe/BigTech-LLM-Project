# neuro-llm-research-lab

`neuro-llm-research-lab` is a production-style ML research engineering project that connects neural signal processing with modern transformer and LLM-style representation learning. It trains classical, convolutional, and transformer models on reproducible neural-style time-series for motor-intent classification, masked reconstruction, and embedding analysis.

The repository is intentionally laptop-friendly: the default smoke pipeline runs on CPU, produces metrics and figures, and writes a Markdown/HTML report without requiring cloud compute.

## Why this project matters

BCI teams need engineers who can move from raw multichannel signals to reproducible decoders, evaluation artifacts, and reliable training infrastructure. AI lab teams need engineers who can build clean PyTorch systems, pretrain sequence models, evaluate representations, and make experiments repeatable.

This project demonstrates both:

- Neural data generation with spike-like events, oscillatory rhythms, line noise, artifacts, labels, metadata, and deterministic splits.
- Signal processing utilities for filtering, spectra, band power, rolling features, normalization, artifact detection, segmentation, and optional wavelets.
- Classical ML, CNN/CNN-LSTM, and transformer encoder models.
- LLM-inspired self-supervised objectives: masked time-series modeling, contrastive learning, and next-window prediction.
- Reproducible PyTorch training with YAML configs, seeds, checkpoints, early stopping, schedulers, AMP support, metrics, local tracking, figures, and reports.

## Architecture

```mermaid
flowchart LR
    A[configs/*.yaml] --> B[CLI / pipeline]
    B --> C[Synthetic neural data]
    C --> D[Preprocess: notch, bandpass, normalize]
    D --> E[Windowed torch datasets]
    E --> F1[Classical baseline]
    E --> F2[CNN / CNN-LSTM]
    E --> F3[Time-series transformer]
    F3 --> G[SSL pretraining]
    G --> H[Fine-tuning]
    F1 --> I[Evaluation]
    F2 --> I
    H --> I
    I --> J[Figures + report]
    I --> K[Local/MLflow/W&B tracking]
```

## Repository layout

```text
src/neuro_llm_lab/      Python package
configs/                CPU-friendly YAML configs
data/                   Generated raw/processed data (ignored)
models/                 Generated checkpoints (ignored)
reports/                Generated reports; smoke sample is tracked
docs/                   Methodology and positioning docs
scripts/                Convenience scripts
tests/                  Unit and smoke tests
.github/workflows/      CI for lint, tests, and smoke pipeline
```

## Setup

```bash
git clone https://github.com/srgangaram-swe/BigTech-LLM-Project.git
cd BigTech-LLM-Project
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install -e ".[dev]"
```

For a CPU-only PyTorch wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quickstart

Run the full smoke pipeline:

```bash
neuro-llm-lab run-full-pipeline --config configs/smoke.yaml
```

Run individual stages:

```bash
neuro-llm-lab generate-data --config configs/example.yaml
neuro-llm-lab preprocess-data --config configs/example.yaml
neuro-llm-lab train-baseline --config configs/example.yaml
neuro-llm-lab train-cnn --config configs/example.yaml
neuro-llm-lab pretrain-transformer --config configs/example.yaml
neuro-llm-lab finetune-transformer --config configs/example.yaml
neuro-llm-lab evaluate-model --model transformer --config configs/example.yaml
neuro-llm-lab generate-report --config configs/example.yaml
```

Run through Make:

```bash
make setup
make test
make pipeline CONFIG=configs/smoke.yaml
```

## Example outputs

A tracked smoke report is included at [reports/smoke/report.md](reports/smoke/report.md). A normal run produces:

- `data/raw/<dataset>/manifest.json`, `metadata.parquet`, and signal arrays.
- `data/processed/<dataset>/windows.npz` and normalization metadata.
- `models/<dataset>/baseline.pkl`, CNN checkpoints, transformer pretraining and fine-tuning checkpoints.
- `reports/<dataset>/report.md`, `report.html`, `summary.json`, and figures.
- `runs/<experiment>/<timestamp>/` local tracking metadata, metrics, params, summaries, and artifacts.

## Methodology

The synthetic generator creates trial-level neural-style recordings with class-dependent mu/beta event-related desynchronization, pink background activity, Poisson spike-like events, mains noise, artifact masks, and trial metadata. Preprocessing uses zero-phase filtering, train-split-only normalization, and sliding windows.

The baseline model trains scikit-learn classifiers on handcrafted spectral/time-domain features. The CNN/CNN-LSTM baseline learns temporal filters directly. The transformer patchifies each multichannel window into tokens, prepends a CLS token, applies positional encodings and multi-head attention, and supports classification, reconstruction, projection, and embedding extraction.

## Results

The smoke configuration is intentionally tiny, so results prove the pipeline rather than benchmark model quality. On the included smoke run, the classical baseline is strong because the synthetic ERD signal is intentionally interpretable through band-power features. The transformer still exercises the full pretrain -> fine-tune -> representation analysis flow.

For more meaningful comparisons, increase `data.n_trials`, `training.epochs`, and `ssl.epochs` in `configs/example.yaml`.

## Reproducibility and MLOps

- All major behavior is configured through YAML.
- Seeds are centralized in `neuro_llm_lab.seed`.
- Dataset fingerprints are derived from generation configs.
- Hardware/runtime/config/metrics/artifacts are tracked locally by default.
- CI runs linting, tests, and a full smoke pipeline.
- Generated data/checkpoints are ignored by Git to keep the repo lightweight.

## Documentation

- [Architecture](docs/architecture.md)
- [Data generation](docs/data_generation.md)
- [Signal processing](docs/signal_processing.md)
- [Modeling](docs/modeling.md)
- [Transformer pretraining](docs/transformer_pretraining.md)
- [Evaluation](docs/evaluation.md)
- [Resume positioning](docs/resume_positioning.md)
- [Neuralink/BCI positioning](docs/neuralink_positioning.md)
- [LLM engineering positioning](docs/llm_engineering_positioning.md)

## Limitations

- The default dataset is synthetic; it is meant to demonstrate engineering judgment, not claim real-world BCI performance.
- No cross-subject transfer benchmark is included yet.
- The transformer is laptop-scale and intentionally small.
- Online decoding, distributed training, and deployment are future extensions.

## Resume bullets

- Built a reproducible neural time-series research platform with synthetic BCI-style data generation, signal preprocessing, PyTorch training, experiment tracking, evaluation, visualization, and report generation.
- Implemented classical feature baselines, CNN/CNN-LSTM models, and a transformer encoder supporting supervised decoding, masked reconstruction pretraining, contrastive learning, and embedding extraction.
- Designed CPU-friendly MLOps infrastructure with YAML configs, deterministic seeds, checkpointing, early stopping, metrics, CI, pre-commit hooks, Docker, and automated smoke reports.

## LinkedIn summary

I built `neuro-llm-research-lab`, a research engineering project that bridges BCI-style neural signal decoding and LLM-style sequence modeling. It includes reproducible synthetic neural data, signal processing, classical and deep learning baselines, transformer pretraining, evaluation, visualization, experiment tracking, CI, Docker, and automated reports. The goal was to demonstrate end-to-end ML engineering across raw signals, representation learning, model training, and research-grade reproducibility.

## Interview positioning

For BCI/Neuralink-style roles, emphasize the end-to-end neural signal pipeline: artifact-aware data generation, filtering, normalization without leakage, windowed decoding, spectral features, motor-intent labels, evaluation, and the path toward online/streaming decoders.

For OpenAI/Anthropic/Google-style ML engineering roles, emphasize the transformer training stack: tokenization via patches, masked modeling, contrastive objectives, fine-tuning, linear probes, reproducibility, experiment tracking, and clean systems design.

## Future work

- Integrate public BCI datasets such as BCI Competition IV or Temple EEG.
- Add online decoding with latency metrics and streaming inference.
- Add distributed training with DDP/FSDP, mixed precision policies, and larger synthetic corpora.
- Add multimodal experiments combining neural signals with text, behavior, or task metadata.
- Add reinforcement learning or adaptive decoders for closed-loop BCI simulations.
- Add model compression, quantization, distillation, ONNX export, and cloud deployment.
