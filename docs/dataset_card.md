# Dataset Card

## Dataset

The default dataset is a deterministic synthetic motor-intent corpus generated
by `neuro_llm_lab.data.synthetic.generate_dataset`.

Each trial is a multichannel neural-style time series with:

- Mu rhythm activity in the 8-13 Hz band.
- Beta rhythm activity in the 13-30 Hz band.
- Class-dependent event-related desynchronization patterns.
- Pink background activity, sparse spike-like events, white sensor noise, and
  mains line noise.
- Optional blink, drift, and electrode-pop artifacts with sample-level masks.
- Trial metadata: label, split, subject, session, artifact flag, and SNR.

## Labels

The default classes are:

- `rest`
- `left_hand`
- `right_hand`
- `feet`

Configs can change the class list and class weights.

## Splits

Splits are stratified at the trial level into train, validation, and test sets.
The preprocessing normalizer is fit on training trials only to avoid leakage.
Deep models are trained on windows, but evaluation pools window probabilities
back to the trial level.

## Why Synthetic Data

Synthetic data keep the repository self-contained, reproducible, and safe to run
without restricted clinical or human-subject data. The generator is designed to
exercise the engineering stack: I/O, preprocessing, baselines, deep training,
self-supervised objectives, metrics, figures, and reports.

## Known Gaps

- Synthetic spectra and artifacts are simplified.
- Subject metadata currently models variability but does not enforce a
  cross-subject evaluation split.
- No demographic or clinical attributes exist in the synthetic dataset.
- Results should be interpreted as pipeline validation, not real-world BCI
  performance.

## Recommended Reporting

When publishing or comparing runs, include:

- Config file and all CLI overrides.
- Dataset fingerprint from the report.
- Number of trials, channels, samples, and windows.
- Trial-level accuracy, macro F1, and ROC-AUC.
- Window-level accuracy for deep models.
- Seed count and confidence intervals when available.
