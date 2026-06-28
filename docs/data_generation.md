# Data Generation

The default dataset is synthetic and BCI-inspired. It is designed to be realistic enough for engineering demonstrations while remaining easy to regenerate on a laptop.

## Generated signal components

- Multi-channel trial recordings with shape `(n_trials, n_channels, n_samples)`.
- Class-dependent mu and beta rhythms that simulate motor-imagery ERD.
- Pink noise to mimic the 1/f structure of local field potentials and EEG/ECoG.
- Poisson spike-like biphasic events.
- Mains line noise at 50/60 Hz.
- Artifacts such as blink-like transients, slow drifts, and electrode pops.
- Per-sample artifact masks and trial-level artifact flags.
- Metadata columns for trial id, label, split, subject, session, artifact flag, and SNR.

## Reproducibility

`DataConfig.seed` drives generation. `dataset_fingerprint` hashes the generation config so a dataset can be tied to the exact parameters that created it.

## Storage

The data writer supports `hdf5`, `npz`, `parquet`, and `torch` formats. Each saved dataset includes:

- `manifest.json`
- `metadata.parquet`
- signal arrays in the chosen format

Generated data are ignored by Git and should be reproduced through the CLI.
