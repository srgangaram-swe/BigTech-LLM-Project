# Telemetry benchmark

## Question and scope

The SynaptiCast telemetry benchmark asks three distinct in-silico questions:

1. **Forecasting:** from strictly pre-command context plus a requested command,
   does the model predict the held-out subject's future simulated cortical
   field-potential segment better than explicit baselines?
2. **Receiving:** from only the observed post-command segment, can an independent
   decoder recover simulator-assigned command-linked structure?
3. **Round trip:** when the same future-only decoder receives the forecast mean,
   does it recover the command used to condition that forecast?

The third question measures internal semantic consistency, not biological
acknowledgement or comprehension. These signals are simulated field potentials,
not implanted intracortical spikes, and the benchmark makes no clinical,
stimulation, safety, or implant-performance claim.

## Reproduce the evidence bundle

```bash
synapticast run-telemetry --config configs/telemetry.yaml
```

The run writes the following under `reports/telemetry/`:

- `report.md`: evidence narrative, limitations, and environment metadata;
- `summary.json`: machine-readable aggregate results;
- `benchmark.csv`: tabular model and baseline estimates for comparison; and
- `figures/*.png`: learning, forecast, calibration, decoding, robustness, and
  systems views.

Treat the config, seed, git revision, dependency versions, device, and
artifact paths as part of the result. PyTorch explicitly limits reproducibility
across versions, platforms, and devices even when seeds are controlled
([documentation](https://docs.pytorch.org/docs/stable/notes/randomness.html)).

## Evaluation protocol

1. Generate subject/session-stratified telemetry and allocate complete subjects
   to train, validation, or test before signal generation.
2. Fit normalization on training trials only.
3. Train the codec and leakage-safe baselines: persistence, command-conditioned
   training mean, ridge context-plus-command forecasting, and a feature-based
   future-only logistic response decoder. Use validation data for early
   stopping and any calibration temperature.
4. Evaluate once on unseen test subjects and retain per-subject/per-seed data.
5. The CLI executes one configured seed per run. For a headline comparison,
   predeclare several seeds, write each run to a distinct output directory, and
   aggregate all runs; never select the best seed.
6. Measure sequential latency on a disclosed environment and run corruption
   stress tests with explicit artifact/packet-loss settings.

The legacy trial-classification table is not comparable to this subject-held-out
telemetry protocol. Its single-seed values remain historical. So do results from
the former next-window objective, whose target patch was visible before the
causal next-patch mask was added.

## Evidence contract

| Question | Evidence | Interpretation guardrail |
|---|---|---|
| Future fidelity | MAE, RMSE, R², correlation, skill vs baselines | Negative skill or R² is valid evidence of failure; do not suppress it. |
| Probabilistic forecast | Gaussian NLL, interval coverage and width, forecast fan | Coverage without interval width can reward uninformative uncertainty. |
| Spectral fidelity | PSD comparison, log-PSD error, spectral fidelity, coherence | Similar spectra do not imply sample-wise or causal accuracy. |
| Observed response | Future-only confusion, accuracy, NLL, Brier, ECE, reliability | This is decodability of simulator structure, not brain understanding. |
| Round trip | Forecast confusion, calibration, selective risk | Report only beside waveform and spectral fidelity. |
| Uncertainty | Subject-cluster confidence intervals and seed dispersion | Trials from one subject are not independent subjects. |
| Robustness | Clean vs configured artifact/packet-loss curves | Corruptions are simulated and may not match device failures. |
| Systems | Latency percentiles and throughput | Record hardware/runtime/batch/warm-up; no hard real-time claim. |

## Plot interpretation

- **Learning curves** diagnose optimization and checkpoint selection; they are
  not generalization evidence by themselves.
- **Forecast fans** overlay observed signal, forecast mean, and central 50%/90%
  Gaussian intervals for qualitative calibration checks.
- **PSD/coherence views** show whether sensorimotor-band and broader spectral
  structure survives forecasting.
- **Reliability and selective-risk plots** show whether confidence supports
  abstention and whether validation-only temperature scaling helps.
- **Observed/round-trip confusion matrices** separate what can be decoded from
  the simulated response from what survives generation and re-decoding.
- **Channel attribution and embedding views** are exploratory model diagnostics,
  not anatomical localization or mechanistic explanations.
- **Held-out-subject interval and seed plots** carry the headline evidence.
- **Latency and corruption plots** expose deployment tradeoffs under the stated
  benchmark environment, not a certified operating envelope.

## Decision rules

A model is not “learning the brain” merely because loss decreases. A credible
telemetry result requires improvement over a named baseline, useful waveform and
spectral fidelity, calibrated uncertainty, subject-disjoint stability, and
round-trip performance that does not trade away signal realism. Failed,
undefined, or negative metrics remain in the evidence bundle.

Progress to real-data claims requires a governed dataset-specific protocol,
appropriate sensor preprocessing, held-out people/sessions, artifact analysis,
and an updated model and dataset card. Recent research on
[flexible causal neural inference under missing measurements](https://www.nature.com/articles/s41551-023-01106-1)
and [brain-signal decoding across implant cohorts](https://www.nature.com/articles/s41551-025-01467-9)
motivates those controls but does not validate this simulator.
