# neuro-llm-research-lab — developer entry points
# All targets assume a virtual environment. Run `make setup` first.

PY ?= python
VENV ?= .venv
ACT := . $(VENV)/bin/activate
CONFIG ?= configs/example.yaml

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Create venv and install the package with dev extras
	$(PY) -m venv $(VENV)
	$(ACT) && pip install --upgrade pip wheel
	$(ACT) && pip install -e ".[dev]"

.PHONY: setup-cpu-torch
setup-cpu-torch: ## Install the CPU-only build of PyTorch (laptop friendly)
	$(ACT) && pip install torch --index-url https://download.pytorch.org/whl/cpu

.PHONY: lint
lint: ## Run ruff + black --check
	$(ACT) && ruff check src tests
	$(ACT) && black --check src tests

.PHONY: format
format: ## Auto-format with ruff + black
	$(ACT) && ruff check --fix src tests
	$(ACT) && black src tests

.PHONY: typecheck
typecheck: ## Static type-check with mypy
	$(ACT) && mypy src

.PHONY: test
test: ## Run the test suite
	$(ACT) && pytest -q

.PHONY: test-fast
test-fast: ## Run tests excluding slow ones
	$(ACT) && pytest -q -m "not slow"

.PHONY: cov
cov: ## Run tests with coverage report
	$(ACT) && pytest --cov=neuro_llm_lab --cov-report=term-missing

.PHONY: generate-data
generate-data: ## Generate the synthetic neural dataset
	$(ACT) && neuro-llm-lab generate-data --config $(CONFIG)

.PHONY: preprocess
preprocess: ## Preprocess + window the raw dataset
	$(ACT) && neuro-llm-lab preprocess-data --config $(CONFIG)

.PHONY: pipeline
pipeline: ## Run the full end-to-end pipeline
	$(ACT) && neuro-llm-lab run-full-pipeline --config $(CONFIG)

.PHONY: dorkllm-web
dorkllm-web: ## Serve the local dorkLLM web chat UI
	$(ACT) && neuro-llm-lab serve-dorkllm --root . --port 8787

.PHONY: report
report: ## Regenerate the Markdown/HTML report from the latest run
	$(ACT) && neuro-llm-lab generate-report --config $(CONFIG)

.PHONY: clean
clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

.PHONY: clean-artifacts
clean-artifacts: ## Remove generated data/models/reports (keeps .gitkeep)
	find data/raw data/processed models reports -type f ! -name '.gitkeep' -delete
	rm -rf runs mlruns

.PHONY: docker-build
docker-build: ## Build the Docker image
	docker build -t neuro-llm-research-lab:latest .

.PHONY: docker-pipeline
docker-pipeline: ## Run the smoke pipeline inside Docker
	docker run --rm -v $(PWD)/reports:/app/reports neuro-llm-research-lab:latest \
		neuro-llm-lab run-full-pipeline --config configs/smoke.yaml
