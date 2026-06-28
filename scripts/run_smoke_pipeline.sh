#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/smoke.yaml}"

python -m neuro_llm_lab.cli run-full-pipeline --config "${CONFIG}"
