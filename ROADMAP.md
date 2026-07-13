# SynaptiCast roadmap

**SynaptiCast — Closed-Loop Neural Telemetry, Decoding & Forecasting** is
organized as six evidence-producing sprints. GitHub milestones and issues are
the source of truth for status; this document records the intended sequence and
the scientific or engineering evidence each sprint must leave behind.

## Delivery principles

- Separate simulated evidence from claims about people, implants, or clinical use.
- Evaluate subject-disjoint generalization before optimizing headline metrics.
- Pair every deep model with honest baselines, calibration, uncertainty, and
  failure analysis.
- Treat real-time performance, provenance, tests, and documentation as model
  requirements.
- Preserve the legacy offline trial benchmark while evolving a causal telemetry
  path with explicit information boundaries.

## Sprint 1 — Causal Bidirectional Neural Telemetry

Issues [#5–#13](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%201%20%E2%80%94%20Causal%20Bidirectional%20Neural%20Telemetry%22)
establish the in-silico benchmark:

- **#5:** leakage-safe, subject-disjoint cortical field-potential simulation.
- **#6:** causally correct next-patch self-supervision.
- **#7:** command-conditioned probabilistic telemetry codec and independent
  response decoder.
- **#8:** forecasting and decoding baselines.
- **#9:** calibration, subject-cluster uncertainty, and round-trip metrics.
- **#10:** publication-grade report and visual evidence.
- **#11:** sequential latency and simulated corruption robustness.
- **#12:** critical-path CI and test gates.
- **#13:** SynaptiCast rebrand and evidence-first documentation.

Exit evidence is a reproducible held-out-subject report that distinguishes
future-signal fidelity, future-only command decodability, and forecast
round-trip consistency. It must not describe simulated command decodability as
biological comprehension.

## Sprint 2 — Real Neural Data & Generalization

Issues [#14–#19](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%202%20%E2%80%94%20Real%20Neural%20Data%20%26%20Generalization%22)
move evaluation beyond synthetic data:

- **#14–#15:** governed BCI Competition IV-2a and NWB adapters.
- **#16:** leave-one-subject-out and held-out-session benchmarks.
- **#17:** subject adaptation and domain-generalization experiments.
- **#18:** quantitative synthetic-to-real shift analysis.
- **#19:** a reproducible dataset registry with lineage and access metadata.

Exit evidence is a governed, dataset-specific generalization report with no
synthetic-to-real performance implication left unstated.

## Sprint 3 — Multimodal Neuroimaging Intelligence

Issues [#20–#25](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%203%20%E2%80%94%20Multimodal%20Neuroimaging%20Intelligence%22)
extend SynaptiCast to imaging and brain networks:

- **#20–#21:** BIDS/fMRIPrep ingestion and a reproducible OpenNeuro workflow.
- **#22:** 4D fMRI and connectome-graph baselines.
- **#23:** EEG or ECoG–fMRI fusion.
- **#24:** permutation-based neuroimaging inference.
- **#25:** provenance-rich brain and connectome visualization.

Exit evidence is a reproducible multimodal analysis with valid statistical
inference, explicit spatial provenance, and dataset governance.

## Sprint 4 — Closed-Loop BCI Control Plane

Issues [#26–#31](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%204%20%E2%80%94%20Closed-Loop%20BCI%20Control%20Plane%22)
turn offline components into an observable experimental system:

- **#26–#28:** versioned APIs, a backpressured WebSocket gateway, and a typed
  React/TypeScript operator console.
- **#29:** adaptive controller simulation.
- **#30:** OpenTelemetry instrumentation and immutable replay logs.
- **#31:** contract, end-to-end, load, and fault-injection tests.

Exit evidence is a replayable simulated loop with bounded failure behavior and
observable latency; it is not a medical-device validation.

## Sprint 5 — NeuroRT Edge Runtime

Issues [#32–#37](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%205%20%E2%80%94%20NeuroRT%20Edge%20Runtime%22)
address deterministic edge execution:

- **#32–#33:** a memory-bounded Rust DSP core and hardware-abstraction protocol.
- **#34:** model export, quantization, and distillation.
- **#35:** deterministic scheduling and ring buffers.
- **#36:** cross-language property and fuzz testing.
- **#37:** signed artifacts and a software bill of materials.

Exit evidence is a hardware-agnostic runtime benchmark with deadline, memory,
numerical-parity, and supply-chain results. This is an experimental runtime,
not an implant operating system or safety-certified firmware.

## Sprint 6 — Scale, Safety & Reproducible v1.0

Issues [#38–#43](https://github.com/srgangaram-swe/SynaptiCast/issues?q=is%3Aissue%20milestone%3A%22Sprint%206%20%E2%80%94%20Scale%2C%20Safety%20%26%20Reproducible%20v1.0%22)
harden the platform:

- **#38–#40:** DDP/FSDP, experiment scheduling and promotion gates, and complete
  data/model/code/environment lineage.
- **#41:** drift and performance monitoring.
- **#42:** privacy, secure-loading, and adversarial review.
- **#43:** reproducible v1.0 evidence and release artifacts.

Exit evidence is a rerunnable release with traceable inputs, controlled model
promotion, documented threats and limitations, and no unsupported safety or
clinical claim.

## Evidence policy

Only subject-disjoint telemetry results repeated across predeclared seeds are
candidates for a headline comparison. The earlier single-seed offline table and
the pre-fix next-window experiment remain historical engineering artifacts;
neither is evidence of causal forecasting performance.
