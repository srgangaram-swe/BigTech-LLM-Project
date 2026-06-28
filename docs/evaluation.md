# Evaluation

Evaluation is split into classification, representation, signal reconstruction, and reporting.

## Classification

The default metric bundle includes:

- accuracy
- macro/weighted F1
- macro precision
- macro recall
- one-vs-rest ROC-AUC where valid
- confusion matrices

## Representation quality

Transformer and CNN embeddings can be evaluated with:

- linear probe accuracy and macro F1
- PCA or optional UMAP projections
- silhouette score
- Fisher class-separability ratio

## Signal quality

Masked modeling outputs are scored with:

- MSE
- MAE
- normalized MSE
- R2
- optional spectral distance utilities

## Reports

`generate_report` writes Markdown, HTML, and JSON summaries including dataset details, metrics, figures, hardware, runtime, limitations, and future work.
