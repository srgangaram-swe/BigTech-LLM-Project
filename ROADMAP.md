# Roadmap

This roadmap turns `neuro-llm-research-lab` from a strong single-machine research
platform into a system that demonstrates production ML engineering at scale. Each
theme maps to tracked issues (see the labels in parentheses).

## Guiding principles

- **Reproducible by default** — every result is seed-controlled and CPU-runnable.
- **Baselines first** — no deep model ships without a classical/CNN comparison.
- **Representation-centric** — evaluate embeddings (probes, separability), not
  just end-task accuracy.
- **Bridge two worlds** — keep the BCI (neural decoding) and LLM
  (sequence-modeling/MLOps) stories legible to both audiences.

---

## Milestone 1 — Credible science (`research`, `evaluation`)

- [ ] **Cross-subject generalization split** — hold out subjects at eval time and
  report the gap vs. within-subject (`data`, `evaluation`).
- [ ] **SSL ablation report** — from-scratch vs. masked/contrastive/next-window,
  with confidence intervals over seeds (`research`).
- [ ] **Statistical significance** — bootstrap CIs and paired tests across seeds
  for the results table (`evaluation`).
- [ ] **Calibration metrics** — ECE / reliability diagrams for the decoders
  (`evaluation`).

## Milestone 2 — Real data (`data`, `research`)

- [ ] **Public BCI dataset adapter** — BCI Competition IV-2a (motor imagery) via
  a `RawDataset`-compatible loader (`data`).
- [ ] **Streaming/online decoding** simulation with a latency budget (`models`).
- [ ] **Domain adaptation** — per-subject fine-tuning / test-time adaptation
  (`research`).

## Milestone 3 — Scale & systems (`infra`)

- [ ] **Distributed training** — `torchrun` DDP path; FSDP for larger encoders.
- [ ] **Throughput/latency benchmarks** — windows/sec, params, and FLOPs per
  model, tracked over time (`infra`).
- [ ] **Mixed-precision policies** and gradient accumulation for larger batches.
- [ ] **Hydra/structured sweeps** for hyperparameter search (`infra`).

## Milestone 4 — Deployment & efficiency (`infra`, `enhancement`)

- [ ] **Model compression** — quantization + knowledge distillation of the
  transformer to a real-time-sized decoder.
- [ ] **ONNX / TorchScript export** and a minimal streaming inference server.
- [ ] **Model registry** — promote/stage checkpoints with metadata.

## Milestone 5 — Multimodal & closed-loop (`research`)

- [ ] **Multimodal fusion** — neural signals + task metadata / behaviour.
- [ ] **Closed-loop RL** — an adaptive decoder in a simulated BCI control loop.

---

## Good first issues

- Add a `logreg`/`gboost` comparison to the results table.
- Add a `--seed` sweep flag to `run_benchmarks.py`.
- Add a wavelet-feature option to the classical baseline.
- Add a `mps` (Apple Silicon) smoke test in CI.

See the [issues board](https://github.com/srgangaram-swe/BigTech-LLM-Project/issues)
for the live list.
