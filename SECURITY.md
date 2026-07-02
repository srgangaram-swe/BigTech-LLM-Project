# Security Policy

## Scope

`neuro-llm-research-lab` is a research/education project that runs locally on
**synthetic data**. It does not collect personal data, expose a network service,
or ship pretrained weights. The main security surface is dependency supply chain
and untrusted checkpoint deserialization.

## Reporting a vulnerability

Please report suspected vulnerabilities privately via GitHub Security Advisories
("Report a vulnerability" on the repository's **Security** tab) rather than a
public issue. Include a description, reproduction, and affected version/commit.
You can expect an initial response within a few days.

## Handling model checkpoints

Checkpoints are loaded with `torch.load(..., weights_only=False)` for local
artifacts you produced. **Do not load checkpoints from untrusted sources** —
pickle-based deserialization can execute arbitrary code. When integrating
external weights, prefer `weights_only=True` or a safetensors format.

## Dependencies

- Runtime dependencies are pinned by lower bound in `pyproject.toml`.
- Dependabot proposes weekly updates (`.github/dependabot.yml`).
- CI runs on every push/PR to catch breakage early.
