# Model card

## Intended use

SynaptiCast is a research-engineering benchmark for neural time-series
classification, representation learning, probabilistic forecasting, and
command-linked response decoding. It is intended to exercise leakage controls,
baselines, calibration, statistics, latency measurement, visualization, and
reproducible software delivery on synthetic data.

It is not intended for diagnosis, therapy, clinical decisions, stimulation
selection, assistive-device control, implant firmware, or safety-critical
real-time use. No output should be interpreted as evidence about a person's
intent, cognition, or response to stimulation.

## Model families

The legacy offline path includes classical feature models, CNN/CNN-LSTM
decoders, and a patchified time-series transformer with supervised and
self-supervised objectives.

The telemetry path uses `NeuralTelemetryCodec`:

- a shared full-context linear phase forecaster plus a channel-aware
  temporal/spectral context encoder;
- a learned command embedding and command-conditioned forecast trunk;
- separate mean and bounded log-variance heads for an elementwise Gaussian
  future distribution; and
- an independent response encoder/decoder that fuses absolute and
  affine-standardized signal features while seeing a future segment only.

The response decoder is evaluated on the observed future and, separately, on
the forecast mean. The latter is **round-trip consistency**: whether a forecast
conditioned on command *c* is decoded back as *c*. It is not an acknowledgement
from a biological system and not proof of comprehension.

## Evaluation design

Telemetry train/validation/test splits hold out complete simulated subjects.
Normalization is fitted on training trials only, checkpoint selection uses
validation loss, and test data are reserved for final evaluation. The evidence
bundle should report multiple seeds and preserve per-seed results.

No single number is sufficient. Required views are:

- deterministic fidelity: MAE, RMSE, R², Pearson correlation, and skill against
  persistence, command-conditioned training-mean, and ridge forecast baselines;
- probabilistic fidelity: Gaussian NLL, central-interval coverage and width;
- spectral fidelity: PSD distance/fidelity and magnitude-squared coherence;
- response and round-trip classification: confusion matrices, accuracy,
  multiclass NLL, Brier score, ECE, reliability diagrams, and selective risk;
- uncertainty: subject-cluster bootstrap intervals that retain within-subject
  dependence; and
- systems evidence: measured sequential latency/throughput and stress tests for
  explicitly simulated artifacts and packet loss.

Calibration temperature and the scalar forecast-interval scale are fit on
validation data only. A
round-trip score is interpreted only beside signal fidelity because a
command-conditioned model could otherwise emit an easily decoded but incorrect
waveform.

The previous single-seed offline benchmark is retained as historical output,
not a current headline estimate. The telemetry CLI currently executes one
configured seed per run; cross-seed aggregation is required before making a
headline comparative claim. The earlier next-window result was produced before
the causal next-patch fix and is not forecasting evidence.

## Known failure modes

- **Simulator shortcut:** models can learn generator-specific spatial or
  spectral rules that do not exist in real recordings.
- **Command shortcut:** round-trip classification can improve without an
  accurate future waveform; fidelity metrics and baselines are mandatory.
- **Distribution shift:** unseen devices, referencing schemes, anatomy,
  sessions, tasks, artifacts, and pathologies are not represented.
- **Factorized uncertainty:** elementwise Gaussian variance does not model full
  temporal/channel covariance or multimodal futures.
- **Decoder circularity:** observed and forecast responses share one learned
  decoder. Its future-only boundary prevents metadata leakage but does not make
  its learned semantics biologically valid.
- **Small-sample uncertainty:** few held-out subjects can produce unstable
  estimates and wide or discrete cluster-bootstrap intervals.
- **Latency portability:** timings depend on hardware, runtime, batch shape,
  warm-up, threading, and software versions; they do not establish a hard
  real-time deadline.

## Real-data gap

The telemetry model has not been validated on implanted intracortical spikes,
human ECoG, scalp EEG, or stimulation-response data. The simulated channels are
broad cortical field-potential motifs, not a claim about a particular sensor or
anatomy. Real-data adapters, leave-one-subject-out evaluation, dataset-specific
preprocessing, and synthetic-to-real shift analysis are Sprint 2 work.

## Governance and responsible use

Only synthetic data ship with the repository. Any real-data extension must
record consent and permitted-use terms, de-identification, access controls,
retention, provenance, preprocessing decisions, cohort exclusions, and subgroup
limitations. Human neural data must not be uploaded to external services
without explicit authorization. Model promotion requires versioned data/code/
environment lineage and review of clinical, privacy, security, and misuse
claims.

Related methodological context includes work on
[causal and missing-data neural inference](https://www.nature.com/articles/s41551-023-01106-1),
[closed-loop neural decoding](https://www.nature.com/articles/s41551-021-00804-y),
and [cross-patient invasive signal decoding with connectomics](https://www.nature.com/articles/s41551-025-01467-9).
