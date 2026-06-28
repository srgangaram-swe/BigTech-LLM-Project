# Neuralink / BCI Positioning

For BCI roles, frame the project around the signal-processing and decoder engineering loop.

## What to emphasize

- Trial-structured multichannel neural signals with labels, artifacts, SNR metadata, and reproducible splits.
- Filtering, normalization, windowing, and artifact-aware evaluation.
- Motor-intent classes and class-dependent sensorimotor rhythms.
- Decoding with classical baselines, CNNs, and transformers.
- Metrics and figures that make model behavior inspectable.
- A clear path toward online decoding, streaming inference, latency budgets, and real neural datasets.

## Interview explanation

"I wanted to build the kind of pipeline a BCI team needs before working with private neural datasets: reproducible data contracts, signal preprocessing, train/test separation, baseline decoders, deep sequence models, evaluation, and reports. The synthetic data are a stand-in, but the architecture is ready to accept real ECoG, EEG, or intracortical recordings."
