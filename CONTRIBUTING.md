# Contributing to neuro-llm-research-lab

Thanks for your interest! This project is a research-engineering platform, so
contributions range from bug fixes to full ablation studies. The bar is:
**reproducible, tested, CPU-runnable by default.**

## Development setup

```bash
git clone https://github.com/srgangaram-swe/BigTech-LLM-Project.git
cd BigTech-LLM-Project
make setup            # venv + editable install with dev extras
make setup-cpu-torch  # CPU-only PyTorch wheel (skip if you have CUDA torch)
pre-commit install    # run linters/formatters on every commit
```

Verify your environment:

```bash
make test
neuro-llm-lab run-full-pipeline --config configs/smoke.yaml
```

## Workflow

1. Open (or claim) an issue describing the change. For experiments, use the
   **Research task** template with a hypothesis and success criteria.
2. Branch from `main`: `git checkout -b feat/<short-name>`.
3. Make the change with **type hints, docstrings, and a test**.
4. Run `make lint` (ruff + black) and `make test`.
5. Open a PR using the template; link the issue.

## Code standards

- **Style:** `ruff` + `black` (line length 100), enforced by pre-commit and CI.
- **Types:** public functions are type-hinted; `make typecheck` runs `mypy`.
- **Tests:** `pytest` under `tests/`; new modules ship with unit tests. Keep the
  suite fast (< a few seconds) and CPU-only.
- **Reproducibility:** seed through `neuro_llm_lab.seed`; no absolute paths; new
  behaviour is configurable via `configs/*.yaml`.
- **No heavy artifacts in Git:** data, checkpoints, and `runs/` are git-ignored.
  The tracked `reports/smoke/` sample is the only committed output.

## Adding a model

Implement it under `src/neuro_llm_lab/models/`, register it in
`models/factory.py`, expose config fields in `config.ModelConfig`, and add a
forward-pass test in `tests/test_models_training.py`.

## Adding a self-supervised objective

Add the loss to `training/ssl.py::SSLTrainer._compute_loss`, a config option in
`config.SSLConfig.objective`, and a test that the loss is finite and decreases.

## Reporting bugs / requesting features

Use the issue templates. Include the output of `neuro-llm-lab info` and the exact
command + config for repros.

By contributing, you agree your contributions are licensed under the project's
[MIT License](LICENSE).
