# SynaptiCast — Causal Bidirectional Neural Telemetry

> **Scope:** This is a deterministic in-silico systems benchmark over simulated
> cortical field potentials. It is not evidence of clinical performance, safe
> stimulation, or biological comprehension.

## Held-out-subject results

| question | model/evidence | result |
|---|---|---:|
| Can the receiver decode the simulated response? | neural response decoder | 0.844 accuracy |
| What does the transparent response baseline achieve? | multinomial logistic regression | 0.938 accuracy |
| Can the system forecast the post-command signal? | neural codec vs persistence | 0.708 skill |
| Does the forecast preserve the requested command semantics? | in-silico round trip | 0.927 accuracy |
| Are 90% intervals calibrated? | Gaussian forecast | 0.921 empirical coverage |
| Does frequency structure survive forecasting? | 1–40 Hz fidelity / coherence | 0.400 / 0.493 |
| Is inference inside the forecast horizon? | warm CPU p95 | 0.362 ms |

## Experimental contract

- 480 trials, 8 channels, 128.0 Hz.
- Subject-disjoint train/validation/test assignment: {'train': [0, 1, 2, 6, 8, 9, 11, 12, 13], 'val': [3, 5, 14], 'test': [4, 7, 10]}.
- The forecaster sees strictly pre-command context plus the randomized command.
- The response decoder sees only the post-command signal—never context, command metadata, or identity.
- Temperature scaling is fit on validation subjects only; confidence intervals resample held-out test subjects.
- NeuralTelemetryCodec has 377,572 trainable parameters; best epoch 21.

## Baselines

| forecast | RMSE | skill vs persistence |
|---|---:|---:|
| neural telemetry codec | 0.5954 | 0.7085 |
| persistence | 1.1027 | 0.0000 |
| command mean | 0.7401 | 0.5495 |
| ridge | 0.7909 | 0.4855 |

## Figures

### Multi-task optimization on subject-disjoint validation data

![Multi-task optimization on subject-disjoint validation data](figures/learning_curves.png)

### Held-out-subject probabilistic neural forecast

![Held-out-subject probabilistic neural forecast](figures/forecast_fan.png)

### Observed versus forecast spectral density

![Observed versus forecast spectral density](figures/spectral_fidelity.png)

### Validation-calibrated response decoder reliability

![Validation-calibrated response decoder reliability](figures/reliability.png)

### Risk when abstaining on uncertain commands

![Risk when abstaining on uncertain commands](figures/selective_risk.png)

### Observed-response decoding and in-silico round-trip consistency

![Observed-response decoding and in-silico round-trip consistency](figures/command_confusions.png)

### Permutation importance by simulated cortical channel

![Permutation importance by simulated cortical channel](figures/channel_importance.png)

### Held-out response representations

![Held-out response representations](figures/response_embedding.png)

### Warm single-trial CPU inference latency

![Warm single-trial CPU inference latency](figures/latency.png)

### Robustness to channel and packet loss

![Robustness to channel and packet loss](figures/corruption_robustness.png)

### Subject-clustered headline confidence intervals

![Subject-clustered headline confidence intervals](figures/headline_intervals.png)

## Interpretation and limits

Positive forecast skill means improvement over repeating the last observed sample.
The command-mean baseline is also reported because it is stronger than persistence;
paired subject-cluster intervals for the neural codec's MSE reduction are in summary.json.
The transparent response baseline outperforms the neural response head in this run and is
reported without hiding the regression.
Round-trip accuracy asks whether the independent response decoder recognizes the command
encoded in a model-generated response. It does **not** mean a brain understands a message.
Absolute values are meaningful only for validating this simulator and software architecture;
real EEG/ECoG/intracortical transfer requires governed public data and prospective validation.

Runtime: 3.44 s on cpu.
