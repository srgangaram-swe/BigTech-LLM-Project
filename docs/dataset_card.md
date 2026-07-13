# Dataset card

## Intended use

SynaptiCast ships deterministic synthetic datasets for software validation,
controlled ablations, leakage tests, and visualization development. They allow
the full pipeline to run without distributing human-subject data.

They are not evidence of performance on people, implants, clinical cohorts, or
real neural acquisition systems. The telemetry signals are simulated cortical
field potentials—not implanted intracortical spike trains—and are not suitable
for physiological, therapeutic, or safety conclusions.

## Dataset families

### Legacy offline motor-intent trials

`neuro_llm_lab.data.synthetic.generate_dataset` creates multichannel trials for
`rest`, `left_hand`, `right_hand`, and `feet` by default. Signals contain
class-linked mu/beta rhythm modulation, pink activity, sensor noise, line noise,
and optional blink, drift, and electrode-pop artifacts. Metadata include trial,
label, split, subject, session, artifact status, and SNR.

This dataset supports the original classification and representation-learning
pipeline. Its stratified trial split is not a subject-disjoint generalization
benchmark; subject metadata and training-only normalization help audit the
pipeline but do not repair that limitation.

### Command-conditioned telemetry

`neuro_llm_lab.telemetry.simulate_telemetry` creates aligned arrays:

- `context`: strictly pre-command signal, shaped trials × channels × samples;
- `future`: observed post-command target;
- `command`, `subject_id`, `session_id`, and `splits`;
- `response_envelope`: the simulator's post-command modulation; and
- when corruption is enabled, `clean_future`, `artifact_mask`, and
  `packet_loss_mask`.

Context and future share oscillatory phase across the boundary. Active commands
induce spatially patterned, continuous mu/beta modulation and a damped evoked
component over spatially correlated 1/f background activity. Subject and
session gains/drift create nuisance variation. Commands are balanced within
subject, and complete subjects are assigned to exactly one of train,
validation, or test before signal generation.

## Evaluation and leakage controls

- Simulator output is deterministic for a fixed argument set and seed.
- Telemetry splits are subject-disjoint and validated at construction time.
- Normalization statistics are estimated from training trials only.
- Validation selects calibration parameters and checkpoints; test labels must
  not tune the system.
- Subject-cluster resampling, rather than independent-trial resampling, is used
  for telemetry confidence intervals.
- Corruptions retain clean targets and exact masks so robustness analyses can
  distinguish altered acquisition from the latent clean signal.

Multiple simulator seeds are required for headline telemetry evidence. PyTorch
reproducibility remains scoped to the recorded software/hardware environment;
identical seeds do not guarantee equality across releases or platforms
([PyTorch guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html)).

## Known failure modes and biases

- Rhythm, evoked-response, 1/f, artifact, and packet-loss models are simplified
  engineering motifs rather than validated neurophysiology.
- Subject/session effects are parameterized nuisance variables, not demographic,
  anatomical, clinical, or device diversity.
- Default command labels borrow motor-task language but do not model intention,
  agency, learning, stimulation, or comprehension.
- The simulator exposes stable command-linked structure that can make decoding
  easier and more stationary than real neural data.
- Channel labels are pseudo-cortical identifiers without electrode geometry,
  tissue location, reference montage, impedance, or acquisition hardware.
- No missing-consent, privacy, demographic, subgroup-fairness, or longitudinal
  clinical questions can be answered with these data.

## Governance and real-data requirements

Synthetic artifacts may be regenerated and shared under the repository license;
configs, seeds, software revision, and dataset fingerprint should accompany any
result. Generated arrays and reports must not be relabelled as measured neural
recordings.

Before adding human data, document the source and citation, ethics/consent basis,
license and permitted uses, de-identification, access and retention controls,
cohort and acquisition details, exclusions, preprocessing lineage, train/test
grouping, and known representation gaps. Dataset-specific cards are required;
this synthetic card cannot govern BCI Competition, NWB, OpenNeuro, ECoG, EEG,
intracortical, or clinical datasets.
