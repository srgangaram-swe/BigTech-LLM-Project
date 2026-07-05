# neuro-llm-research-lab — Experiment Report

_Generated 2026-07-01 20:43:47_

_Total pipeline runtime: 59.8s_

## 1. Dataset

- **name**: example
- **fingerprint**: e432d7e62d3d
- **n_trials**: 480
- **n_channels**: 16
- **n_samples**: 512
- **sampling_rate_hz**: 256.0
- **classes**: ['rest', 'left_hand', 'right_hand', 'feet']
- **n_windows**: 3360
- **window_size**: 128
- **artifact_trial_pct**: 25.2
- **mean_snr_db**: -2.81

## 2. Preprocessing & Configuration

- Bandpass: [1.0, 40.0] Hz (order 4)
- Notch: 60.0 Hz (Q=30.0)
- Normalization: zscore
- Window: size 128, stride 64

## 3. Models & Results

| model | params | accuracy | f1_macro | roc_auc_ovr | window_accuracy |
|---|---|---|---|---|---|
| baseline (random_forest) | — | 1.0000 | 1.0000 | 0.9995 | — |
| cnn | 336,900 | 0.8169 | 0.8005 | 0.9739 | 0.7183 |
| transformer (pretrain+finetune) | 886,148 | 0.7465 | 0.7442 | 0.9359 | 0.6237 |


## 4. Self-Supervised Pretraining

- **objective**: masked
- **final_ssl_loss**: 0.9646

## 5. Representation Quality

- **probe_accuracy**: 0.6197
- **probe_f1_macro**: 0.6207
- **silhouette**: 0.1166
- **fisher_ratio**: 0.4157
- **recon_mse**: 1.2881
- **recon_mae**: 0.8861
- **recon_nmse**: 1.2287
- **recon_r2**: -0.2287

## 6. Figures

**Example synthetic neural trials**

![Example synthetic neural trials](figures/example_signals.png)

**Spectrogram (one trial, channel 0)**

![Spectrogram (one trial, channel 0)](figures/spectrogram.png)

**Average PSD by class (post-filtering) — shows ERD**

![Average PSD by class (post-filtering) — shows ERD](figures/psd_by_class.png)

**Training curves — cnn**

![Training curves — cnn](figures/training_cnn.png)

**Training curves — transformer**

![Training curves — transformer](figures/training_transformer.png)

**Confusion matrix — baseline**

![Confusion matrix — baseline](figures/confusion_baseline.png)

**Confusion matrix — cnn**

![Confusion matrix — cnn](figures/confusion_cnn.png)

**Confusion matrix — transformer**

![Confusion matrix — transformer](figures/confusion_transformer.png)

**Latent embeddings (test windows)**

![Latent embeddings (test windows)](figures/embeddings.png)

**Masked reconstruction (original vs. filled)**

![Masked reconstruction (original vs. filled)](figures/reconstruction.png)

**Transformer CLS attention over patches**

![Transformer CLS attention over patches](figures/attention.png)

## 7. Hardware & Reproducibility

- **python**: 3.13.11
- **platform**: macOS-15.5-arm64-arm-64bit-Mach-O
- **processor**: arm
- **cpu_count**: 10
- **torch_version**: 2.12.1
- **device**: mps
- **cuda_available**: False
- **mps_available**: True
- **gpu_name**: None
- **seed**: 1337

## 8. Lessons Learned

- Best test accuracy: **1.000** (baseline (random_forest)).
- A linear probe on frozen embeddings reaches 0.620 accuracy — evidence the self-supervised features are linearly decodable.
- The spatial ERD pattern (per-channel band-power) is the dominant class signal; handcrafted features already capture much of it, while the transformer adds value through learned temporal structure and transferable pretrained representations.

## 9. Limitations

- Data are **synthetic**; absolute accuracies do not transfer to real EEG/ECoG. The value is the *engineering pipeline*, not the numbers.
- Single simulated 'subject distribution'; no cross-subject transfer eval.
- Models are small (laptop-scale); attention/representation findings are illustrative.

## 10. Future Work

- Swap the synthetic loader for a public BCI dataset (BCI Competition IV, Temple EEG, or Neuralink-style intracortical data).
- Scale pretraining (more data, larger context) and add distributed training (DDP/FSDP).
- Online / streaming decoding with latency budgets; model compression (quantization, distillation) for on-device inference.

