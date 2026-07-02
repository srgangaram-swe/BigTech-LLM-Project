# Benchmark Sweeps

This project includes a reproducible sweep runner for the central research
question: does self-supervised pretraining improve a transformer decoder over
training from scratch?

## What It Compares

The sweep runs:

- `scratch`: supervised transformer fine-tuning from random initialization.
- `pretrained_masked`: masked time-series modeling, then fine-tuning.
- `pretrained_contrastive`: contrastive representation learning, then fine-tuning.
- `pretrained_next_window`: next-patch prediction, then fine-tuning.

Each run also trains the classical baseline and CNN so the transformer result
has context. The headline metric is trial-level test accuracy: deep model window
probabilities are averaged across all windows in the same trial before scoring.
That makes the comparison fair against the classical baseline, which consumes one
feature vector per trial.

## Run The Sweep

```bash
python scripts/run_benchmarks.py \
  --config configs/example.yaml \
  --output reports/benchmark_sweep
```

For a quick local check:

```bash
python scripts/run_benchmarks.py \
  --config configs/smoke.yaml \
  --output reports/benchmark_smoke \
  --max-runs 2
```

Useful overrides:

```bash
python scripts/run_benchmarks.py \
  --config configs/example.yaml \
  --output reports/benchmark_sweep \
  --seeds 1337,1338,1339 \
  --set training.epochs=12 \
  --set ssl.epochs=8 \
  --set data.n_trials=360
```

## Outputs

The runner writes:

- `summary.json`: machine-readable run records.
- `summary.csv`: spreadsheet-friendly run records.
- `benchmark_results.md`: a Markdown report with the comparison table.
- `figures/transformer_accuracy.png`: a bar chart of transformer accuracy.
- Per-run pipeline reports under `reports/<generated-data-name>/`.

## Current Included Example

The repository tracks a single example-config report at
[`reports/example/report.md`](../reports/example/report.md). It is not a
multi-seed scientific claim; it is a real, reproducible reference run that shows
the artifacts, figures, and trial-level reporting format expected from the
benchmark stack.

The current single-seed sweep under
[`reports/example/benchmark_sweep`](../reports/example/benchmark_sweep/benchmark_results.md)
produced:

| variant | trial accuracy | window accuracy | macro F1 | probe accuracy |
|---|---:|---:|---:|---:|
| supervised from scratch | 0.7606 | 0.6398 | 0.7439 | 0.6419 |
| masked pretraining | 0.7465 | 0.6237 | 0.7442 | 0.6197 |
| contrastive pretraining | 0.7746 | 0.6197 | 0.7718 | 0.6137 |
| next-window pretraining | 0.8592 | 0.6539 | 0.8559 | 0.6338 |

For publishable claims, run at least three seeds and report mean plus confidence
intervals. The roadmap includes bootstrap CIs and paired significance tests as a
future evaluation milestone.
