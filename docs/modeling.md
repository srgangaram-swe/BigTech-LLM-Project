# Modeling

The project includes three model families that represent a realistic progression from interpretable baselines to modern sequence models.

## Classical baseline

`ClassicalBaseline` trains logistic regression, random forest, or gradient boosting on handcrafted signal features. This provides a strong sanity check: if the synthetic ERD signal is present, band-power features should decode it.

## CNN / CNN-LSTM

`CNN1D` learns temporal filters directly from `(channels, time)` windows. The optional bidirectional LSTM captures longer temporal context after convolutional downsampling. The model exposes `embed` for representation analysis.

## Time-series transformer

`TimeSeriesTransformer` treats short multichannel signal patches as tokens:

1. Window `(C, T)` -> patch sequence `(N, C * patch_size)`.
2. Linear projection to `d_model`.
3. CLS token and positional encoding.
4. Transformer encoder.
5. Task heads for classification, reconstruction, and projection.

The transformer supports supervised fine-tuning, masked reconstruction, contrastive pretraining, next-window prediction, and embedding extraction.
