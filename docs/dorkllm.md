# dorkLLM Upgrade

dorkLLM is the next step beyond the original smokeable research demo. It has two
parts:

- A stronger neural-signal transformer path for serious experiments.
- A local chat interface that lets you interrogate the repo's own configs,
  reports, and benchmark results.

## Model Direction

`configs/dorkllm.yaml` is the scale-up config. Compared with the tracked example
run, it increases:

- Trials: `480 -> 2400`
- Channels: `16 -> 32`
- Simulated subjects: `4 -> 12`
- Context: `2.0s -> 2.5s`
- Transformer width: `128 -> 192`
- Transformer depth: `4 -> 6`

It also moves the transformer to `encoder_type: gated`, which replaces the stock
PyTorch encoder layer with:

- RMSNorm pre-normalization.
- Multi-head self-attention.
- SwiGLU feed-forward blocks.
- Stochastic depth across residual branches.
- The existing convolutional tokenizer before patchification.

The SSL objective is `next_window` because the tracked single-seed sweep found it
to be the strongest transformer pretraining route:

| variant | trial accuracy | macro F1 |
|---|---:|---:|
| supervised from scratch | 0.7606 | 0.7439 |
| masked pretraining | 0.7465 | 0.7442 |
| contrastive pretraining | 0.7746 | 0.7718 |
| next-window pretraining | 0.8592 | 0.8559 |

## Run The Scale-Up

```bash
neuro-llm-lab run-full-pipeline --config configs/dorkllm.yaml
```

For a quick architecture smoke test:

```bash
neuro-llm-lab run-full-pipeline \
  --config configs/dorkllm.yaml \
  --set data.name=dorkllm_smoke \
  --set data.n_trials=96 \
  --set data.n_channels=8 \
  --set data.n_subjects=3 \
  --set data.trial_seconds=1.5 \
  --set preprocess.window_size=64 \
  --set preprocess.window_stride=64 \
  --set model.d_model=48 \
  --set model.n_heads=4 \
  --set model.n_layers=2 \
  --set model.max_patches=16 \
  --set training.epochs=2 \
  --set ssl.epochs=2 \
  --set training.batch_size=32 \
  --set training.device=cpu
```

## Web App

```bash
neuro-llm-lab serve-dorkllm --root . --port 8787
```

Open `http://127.0.0.1:8787`.

The app is intentionally local-first. By default it uses TF-IDF retrieval over
README, docs, configs, and tracked reports, then drafts a grounded answer with
source citations. If you later run an OpenAI-compatible local or hosted chat
endpoint, set:

```bash
export DORKLLM_OPENAI_BASE_URL=http://localhost:8000/v1
export DORKLLM_API_KEY=...
export DORKLLM_MODEL=...
```

The same retrieved context will be sent to that provider for generation.

## What Still Makes It Not Frontier Yet

- The data are still synthetic.
- There is no cross-subject holdout benchmark yet.
- No multi-seed confidence intervals are tracked for the dorkLLM scale-up config.
- The chat UI is a grounded project copilot, not a trained general language
  model.

Those are the right next targets: public BCI adapters, larger pretraining runs,
multi-seed statistical reporting, and eventually a real instruction-tuned model
for the chat surface.
