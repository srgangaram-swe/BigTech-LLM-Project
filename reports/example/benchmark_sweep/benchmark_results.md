# Benchmark Sweep Results

Generated: 2026-07-01 20:47:45

## Command

```bash
python scripts/run_benchmarks.py --config configs/example.yaml --output reports/example/benchmark_sweep
```

## Summary

| variant | pretrained | ssl objective | seed | transformer accuracy | window accuracy | f1 macro | probe accuracy | ssl loss | runtime sec |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| scratch | False | none | 1337 | 0.7606 | 0.6398 | 0.7439 | 0.6419 | - | 48.2190 |
| pretrained_masked | True | masked | 1337 | 0.7465 | 0.6237 | 0.7442 | 0.6197 | 0.9646 | 60.4910 |
| pretrained_contrastive | True | contrastive | 1337 | 0.7746 | 0.6197 | 0.7718 | 0.6137 | 1.9177 | 58.4510 |
| pretrained_next_window | True | next_window | 1337 | 0.8592 | 0.6539 | 0.8559 | 0.6338 | 0.3036 | 48.2160 |

![Transformer benchmark accuracy](figures/transformer_accuracy.png)

## Notes

- Accuracy is trial-level: deep model window probabilities are averaged per trial.
- The classical baseline is already trial-level, so the table is apples-to-apples.
- Use multiple seeds for publishable claims; a single seed is a smoke benchmark.
