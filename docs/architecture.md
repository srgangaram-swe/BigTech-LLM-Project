# Architecture

SynaptiCast contains two deliberately separate research paths. The legacy path
supports reproducible offline trial classification and representation learning.
The telemetry path tests a narrower causal question: given only pre-command
context and a command, can a model forecast a simulated post-command cortical
field-potential segment, and does an independent future-only decoder recover
command-linked structure from an observed or forecast response?

## 1. Legacy offline trial pipeline

`Config.load` resolves YAML and dotted overrides. Pipeline stages then generate
synthetic motor-intent trials, preprocess/filter/normalize/window them, train
classical, CNN/CNN-LSTM, or transformer models, evaluate pooled trial
predictions and representations, and write tracked figures and reports.

This path also hosts masked, contrastive, and next-patch self-supervision. The
next-patch objective now applies a causal attention mask: prediction at patch
*t* targets patch *t + 1* and cannot attend to that target or later patches.
Results produced by the earlier target-visible implementation are historical
and must not be reported as forecasting evidence.

## 2. Causal command-conditioned telemetry path

The telemetry path has explicit information boundaries:

```text
pre-command context ─┐
                     ├─ forecaster ── Gaussian future (mean, variance)
command ─────────────┘                         │
                                               └─ future-only decoder
observed future ────────────────────────────────── future-only decoder
```

- `simulate_telemetry` creates continuous context/future pairs of simulated
  cortical field potentials with oscillatory phase continuity, command-linked
  mu/beta modulation, a damped evoked component, spatially correlated 1/f
  activity, subject/session variability, and optional fully masked artifacts
  and packet loss.
- Complete subjects are allocated to train, validation, or test before signals
  are generated. Command allocation is balanced within subject to reduce
  command/identity confounding.
- Training-only per-channel statistics normalize context and future arrays.
  Validation selects the checkpoint; test subjects remain unseen.
- `NeuralTelemetryCodec.forecast` accepts only pre-command context and command.
  A shared full-context linear path continues signal phase while a
  command-conditioned nonlinear path predicts residual response dynamics. The
  sum parameterizes an elementwise heteroscedastic Gaussian over the future.
- `decode_response` accepts only a post-command signal. It cannot access
  context, command, subject, session, or split metadata. The same decoder is
  applied independently to the observed future and to the forecast mean.

The joint objective combines Gaussian negative log likelihood, spectral
distance, observed-future command cross-entropy, and forecast round-trip
cross-entropy. Forecast fidelity and uncertainty must be evaluated alongside
round-trip classification: because the forecast is command-conditioned,
round-trip accuracy alone could reward a command-coded but physiologically
implausible waveform.

## Evidence and reporting

The canonical experiment is:

```bash
synapticast run-telemetry --config configs/telemetry.yaml
```

It writes `report.md`, `summary.json`, `benchmark.csv`, and figures under
`reports/telemetry/`. The evidence contract covers:

- forecast error and skill against explicit baselines;
- Gaussian likelihood and interval coverage;
- PSD fidelity and coherence;
- future-only and round-trip confusion, NLL, Brier score, ECE, reliability, and
  selective risk;
- subject-cluster confidence intervals;
- sequential inference latency and corruption stress tests.

See [the telemetry benchmark](telemetry_benchmark.md) for interpretation rules.
Exact reproducibility is scoped to the recorded environment: PyTorch notes that
results are not guaranteed across releases, platforms, or CPU/GPU execution
even with identical seeds ([reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html)).

## Boundaries

These are simulated cortical field potentials, not implanted intracortical
spikes, measured human EEG/ECoG, a stimulation waveform, or a biophysical brain
model. Decoding a simulator-assigned command from a simulated response shows
statistical decodability under the generator; it does not show that a brain or
BCI “understands” a message. The repository makes no clinical, therapeutic,
safety, or real-time implant claim.
