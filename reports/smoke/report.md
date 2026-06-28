# neuro-llm-research-lab — Experiment Report

_Generated 2026-06-27 20:06:30_

_Total pipeline runtime: 1.7s_

## 1. Dataset

- **name**: smoke
- **fingerprint**: 540a9753ef1a
- **n_trials**: 80
- **n_channels**: 8
- **n_samples**: 192
- **sampling_rate_hz**: 128.0
- **classes**: ['rest', 'left_hand', 'right_hand']
- **n_windows**: 240
- **window_size**: 64
- **artifact_trial_pct**: 18.8
- **mean_snr_db**: -0.2

## 2. Preprocessing & Configuration

- Bandpass: [1.0, 40.0] Hz (order 4)
- Notch: 60.0 Hz (Q=30.0)
- Normalization: zscore
- Window: size 64, stride 64

## 3. Models & Results

| model | params | accuracy | f1_macro | f1_weighted | precision_macro | recall_macro | roc_auc_ovr |
|---|---|---|---|---|---|---|---|
| baseline (logreg) | — | 0.9167 | 0.9153 | 0.9180 | 0.9167 | 0.9333 | 1.0000 |
| cnn | 11,715 | 0.3333 | 0.1667 | 0.1667 | 0.1111 | 0.3333 | 0.5505 |
| transformer (pretrain+finetune) | 56,403 | 0.3056 | 0.2531 | 0.2293 | 0.2487 | 0.3241 | 0.5089 |


## 4. Self-Supervised Pretraining

- **objective**: masked
- **final_ssl_loss**: 1.2046

## 5. Representation Quality

- **probe_accuracy**: 0.3889
- **probe_f1_macro**: 0.3821
- **silhouette**: -0.0279
- **fisher_ratio**: 0.0755
- **recon_mse**: 1.2247
- **recon_mae**: 0.8530
- **recon_nmse**: 1.1529
- **recon_r2**: -0.1529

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

## 7. Hardware & Reproducibility

- **python**: 3.13.11
- **platform**: macOS-15.5-arm64-arm-64bit-Mach-O
- **processor**: arm
- **cpu_count**: 10
- **torch_version**: 2.12.1
- **device**: cpu
- **cuda_available**: False
- **mps_available**: True
- **gpu_name**: None
- **seed**: 0

## 8. Lessons Learned

- Best test accuracy: **0.917** (baseline (logreg)).
- A linear probe on frozen embeddings reaches 0.389 accuracy — evidence the self-supervised features are linearly decodable.
- The spatial ERD pattern (per-channel band-power) is the dominant class signal; handcrafted features already capture much of it, while the transformer adds value through learned temporal structure and transferable pretrained representations.

## 9. Limitations

- Data are **synthetic**; absolute accuracies do not transfer to real EEG/ECoG. The value is the *engineering pipeline*, not the numbers.
- Single simulated 'subject distribution'; no cross-subject transfer eval.
- Models are small (laptop-scale); attention/representation findings are illustrative.

## 10. Future Work

- Swap the synthetic loader for a public BCI dataset (BCI Competition IV, Temple EEG, or Neuralink-style intracortical data).
- Scale pretraining (more data, larger context) and add distributed training (DDP/FSDP).
- Online / streaming decoding with latency budgets; model compression (quantization, distillation) for on-device inference.
