<!-- Thanks for contributing! Keep PRs focused and small where possible. -->

## Summary

<!-- What does this change and why? Link the issue: Closes #123 -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Research experiment / benchmark
- [ ] Docs / infra
- [ ] Refactor (no behaviour change)

## How was it validated?

<!-- Commands run, configs used, metrics before/after. -->

```bash
make test
neuro-llm-lab run-full-pipeline --config configs/smoke.yaml
```

## Checklist

- [ ] `make lint` and `make test` pass locally
- [ ] Added/updated tests for the change
- [ ] Updated docs / README / CHANGELOG if user-facing
- [ ] No absolute paths, secrets, or large binaries committed
- [ ] Reproducible: seed-controlled and CPU-runnable by default
