# CPU-only image — runs the full pipeline on a laptop or in CI without a GPU.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=4 \
    MPLBACKEND=Agg

WORKDIR /app

# System deps kept minimal; h5py/scipy wheels are manylinux so no build toolchain needed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only torch first to keep the layer cache warm across code changes.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# Install dependencies from project metadata.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Bring in the rest (configs, scripts, tests, docs).
COPY . .

# Non-root for safety.
RUN useradd --create-home runner && chown -R runner:runner /app
USER runner

ENTRYPOINT ["neuro-llm-lab"]
CMD ["--help"]
