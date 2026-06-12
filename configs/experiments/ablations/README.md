# Ablation Configs

Put ablation sweep configs in this folder.

Suggested naming:

- `timefreq_tail_stats.yaml`
- `timefreq_self_contrast.yaml`
- `timefreq_frequency_position.yaml`

Current server configs:

- `timefreq_core_ablation_server.yaml`: core module ablations around the current time-frequency baseline.
- `timefreq_data_norm_ablation_server.yaml`: normalization path ablation for time/frequency inputs.
- `pu_1p_input_processing_tiny.yaml`: one-seed PU `train_1p` SimpleTransformer comparison
  over the full 0.1 s signal, the full signal resampled to 1024 points, and
  the first 1024 original points. The model supports time, global FFT,
  patch-then-FFT, and Conv2d-tokenized STFT representations. The current YAML
  enables the full-window global FFT and STFT runs; other runs are commented.
