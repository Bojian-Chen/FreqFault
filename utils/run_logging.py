def safe_tag(value):
    text = str(value)
    safe_chars = []
    for char in text:
        if char.isalnum() or char in ["-", "_", "."]:
            safe_chars.append(char)
        else:
            safe_chars.append("-")
    return "".join(safe_chars).strip("-") or "none"


def run_core_lines(args):
    lines = [
        "stage: %s" % args.stage,
        "model_arch: %s" % args.model_arch,
        "model_size: %s" % args.model_size,
        "devices: %s" % (getattr(args, "devices", "") or getattr(args, "device", "auto")),
        "distributed: %s" % bool(getattr(args, "distributed", False)),
        "world_size: %d" % int(getattr(args, "world_size", 1)),
        "pretrain_method: %s" % args.pretrain_method,
        "save_logs: %s" % bool(getattr(args, "save_logs", True)),
        "mae_mask_ratio: %.8g" % float(getattr(args, "mae_mask_ratio", 0.0)),
        "mae_decoder_embed_dim: %d" % int(getattr(args, "mae_decoder_embed_dim", 0)),
        "mae_decoder_depth: %d" % int(getattr(args, "mae_decoder_depth", 0)),
        "mae_decoder_heads: %d" % int(getattr(args, "mae_decoder_heads", 0)),
        "precision: %s" % args.precision,
        "pretrain_batch_size: %d" % args.pretrain_batch_size,
        "finetune_batch_size: %d" % args.finetune_batch_size,
        "finetune_shot: %d" % int(getattr(args, "finetune_shot", 0)),
        "finetune_method: %s" % getattr(args, "finetune_method", "train"),
        "knn_neighbors: %d" % int(getattr(args, "knn_neighbors", 5)),
        "knn_reference_split: %s"
        % getattr(args, "knn_reference_split", "val"),
        "knn_feature_space: %s" % getattr(args, "knn_feature_space", "backbone"),
        "eval_batch_size: %d" % int(getattr(args, "eval_batch_size", 0)),
        "pretrain_train_subset_ratio: %.8g"
        % float(getattr(args, "pretrain_train_subset_ratio", 1.0)),
        "pretrain_val_subset_ratio: %.8g"
        % float(
            getattr(args, "pretrain_subset_ratio", None)
            if getattr(args, "pretrain_subset_ratio", None) is not None
            else getattr(args, "pretrain_val_subset_ratio", 1.0)
        ),
        "finetune_val_subset_ratio: %.8g"
        % float(getattr(args, "finetune_val_subset_ratio", 1.0)),
        "finetune_test_subset_ratio: %.8g"
        % float(getattr(args, "finetune_test_subset_ratio", 1.0)),
        "pretrain_lr: %.8g" % float(getattr(args, "lr", 0.0)),
        "pretrain_weight_decay: %.8g" % float(getattr(args, "weight_decay", 0.0)),
        "pretrain_lr_scheduler: %s" % getattr(args, "lr_scheduler", "none"),
        "pretrain_warmup_ratio: %.8g" % float(getattr(args, "warmup_ratio", 0.0)),
        "finetune_lr: %.8g" % float(getattr(args, "finetune_lr", 0.0)),
        "finetune_backbone_lr_scale: %.8g"
        % float(getattr(args, "finetune_backbone_lr_scale", 1.0)),
        "finetune_weight_decay: %.8g"
        % float(getattr(args, "finetune_weight_decay", 0.0)),
        "train_acc_patience_before_val: %d"
        % int(getattr(args, "train_acc_patience_before_val", 0)),
        "early_stopping_patience: %d"
        % int(getattr(args, "early_stopping_patience", 0)),
        "contrastive_projection_dim: %d" % args.contrastive_projection_dim,
        "contrastive_diff_sr_negatives: %s"
        % bool(getattr(args, "contrastive_diff_sr_negatives", False)),
        "time_self_contrast_weight: %.8g"
        % float(getattr(args, "time_self_contrast_weight", 0.0)),
        "freq_self_contrast_weight: %.8g"
        % float(getattr(args, "freq_self_contrast_weight", 0.0)),
        "time_fft_recon_bins: %d" % int(getattr(args, "time_fft_recon_bins", 0)),
        "window_seconds: %.8g" % args.window_seconds,
        "input_length_mode: %s"
        % getattr(args, "input_length_mode", "auto"),
        "input_target_len: %d"
        % int(getattr(args, "input_target_len", 0)),
    ]
    if args.model_arch in ["time_only", "timefreq"]:
        lines.append("time_patch_seconds: %.8g" % args.time_patch_seconds)
        lines.append(
            "time_patch_attention: %s"
            % getattr(args, "time_patch_attention", "lipm_mhsa")
        )
        lines.append("time_transformer_layers: %d" % args.time_transformer_layers)
    if args.model_arch == "timefreq":
        lines.append(
            "timefreq_fusion: %s"
            % getattr(args, "timefreq_fusion", "concat")
        )
    if args.model_arch in ["freq_only", "timefreq"]:
        lines.append("freq_max_bins: %d" % args.freq_max_bins)
        lines.append(
            "freq_tail_stats: %s"
            % bool(getattr(args, "freq_tail_stats", True))
        )
        lines.append("freq_transformer_layers: %d" % args.freq_transformer_layers)
        lines.append(
            "freq_fft_source_normalize: %s"
            % getattr(args, "freq_fft_source_normalize", "none")
        )
        lines.append("freq_data_normalize: %s" % getattr(args, "freq_data_normalize", "inherit"))
    if args.model_arch in ["time_only", "timefreq"]:
        lines.append("time_data_normalize: %s" % getattr(args, "time_data_normalize", "inherit"))
    if args.model_arch == "stft_vit":
        lines.append("stft_window_seconds: %.8g" % args.stft_window_seconds)
        lines.append("stft_stride_seconds: %.8g" % args.stft_stride_seconds)
        lines.append("stft_band_edges_hz: %s" % args.stft_band_edges_hz)
        lines.append("stft_patch_freq_bins: %d" % args.stft_patch_freq_bins)
        lines.append("stft_patch_time_frames: %d" % args.stft_patch_time_frames)
        lines.append("stft_cls_tokens: %d" % args.stft_cls_tokens)
        lines.append("stft_transformer_layers: %d" % args.stft_transformer_layers)
    if args.model_arch == "unifault":
        lines.append("unifault_resample_len: %d" % args.unifault_resample_len)
    if args.model_arch == "TF-ProFM":
        lines.extend([
            "tf_profm_input_len: %d" % args.tf_profm_input_len,
            "tf_profm_patch_len: %d" % args.tf_profm_patch_len,
            "tf_profm_num_patches: %d" % args.tf_profm_num_patches,
            "tf_profm_d_model: %d" % args.tf_profm_d_model,
            "tf_profm_d_ffn: %d" % args.tf_profm_d_ffn,
            "tf_profm_layers: %d" % args.tf_profm_layers,
            "tf_profm_heads: %d" % args.tf_profm_heads,
            "tf_profm_feature_dim: %d" % args.tf_profm_feature_dim,
            "tf_profm_instance_dim: %d" % args.tf_profm_instance_dim,
            "tf_profm_cluster_dim: %d" % args.tf_profm_cluster_dim,
            "tf_profm_temperature: %.8g" % args.tf_profm_temperature,
            "tf_profm_time_shift: %d" % args.tf_profm_time_shift,
            "tf_profm_noise_std: %.8g" % args.tf_profm_noise_std,
        ])
    if args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        lines.extend([
            "cnn_baseline_input_len: %d" % args.cnn_baseline_input_len,
            "cnn_baseline_embedding_dim: %d"
            % args.cnn_baseline_embedding_dim,
            "cnn_baseline_pool_bins: %d" % args.cnn_baseline_pool_bins,
            "cnn_baseline_input_representation: %s"
            % args.cnn_baseline_input_representation,
            "cnn_patch_fft_bins_per_patch: %d"
            % args.cnn_patch_fft_bins_per_patch,
        ])
    if args.model_arch == "SimpleTransformer":
        lines.extend([
            "cnn_baseline_input_len: %d" % args.cnn_baseline_input_len,
            "cnn_baseline_input_representation: %s"
            % args.cnn_baseline_input_representation,
            "cnn_patch_fft_bins_per_patch: %d"
            % args.cnn_patch_fft_bins_per_patch,
            "simple_transformer_patch_size: %d"
            % args.simple_transformer_patch_size,
            "simple_transformer_d_model: %d"
            % args.simple_transformer_d_model,
            "simple_transformer_heads: %d"
            % args.simple_transformer_heads,
            "simple_transformer_layers: %d"
            % args.simple_transformer_layers,
            "simple_transformer_ffn_multiplier: %d"
            % args.simple_transformer_ffn_multiplier,
            "stft_patch_freq_bins: %d" % args.stft_patch_freq_bins,
            "stft_patch_time_frames: %d" % args.stft_patch_time_frames,
        ])
    if args.model_arch == "LSTM":
        lines.extend([
            "lstm_input_len: %d" % args.lstm_input_len,
            "lstm_patch_len: %d" % args.lstm_patch_len,
            "lstm_num_patches: %d" % args.lstm_num_patches,
            "lstm_d_model: %d" % args.lstm_d_model,
            "lstm_layers: %d" % args.lstm_layers,
            "lstm_feature_dim: %d" % args.lstm_feature_dim,
            "lstm_head_hidden: %d" % args.lstm_head_hidden,
            "lstm_activation: %s" % args.lstm_activation,
        ])
    if args.model_arch == "MOMENT":
        lines.extend([
            "moment_baseline: Hugging-Face pretrained MOMENT",
            "moment_hf_model: %s" % args.moment_hf_model,
            "moment_input_len: %d" % args.moment_input_len,
            "moment_embedding_reduction: mean",
            "moment_freeze_backbone: %s"
            % bool(args.moment_freeze_backbone),
            "moment_gradient_checkpointing: %s"
            % bool(args.moment_gradient_checkpointing),
            "moment_local_files_only: %s"
            % bool(args.moment_local_files_only),
        ])
    if args.model_arch == "GPT4TS":
        lines.extend([
            "gpt4ts_baseline: official-style pretrained GPT-2 adaptation",
            "gpt4ts_hf_model: %s" % args.gpt4ts_hf_model,
            "gpt4ts_patch_size: %d" % args.gpt4ts_patch_size,
            "gpt4ts_stride: %d" % args.gpt4ts_stride,
            "gpt4ts_layers: %d" % args.gpt4ts_layers,
            "gpt4ts_local_files_only: %s"
            % bool(args.gpt4ts_local_files_only),
            "gpt4ts_input_length: native",
            "gpt4ts_gpt_trainable: layernorm_and_position_embedding",
        ])
    if args.model_arch == "C-Transformer":
        lines.extend([
            "c_transformer_input_len: %d" % args.c_transformer_input_len,
            "c_transformer_cnn_channels: %s"
            % args.c_transformer_cnn_channels,
            "c_transformer_kernel_sizes: %s"
            % args.c_transformer_kernel_sizes,
            "c_transformer_strides: %s" % args.c_transformer_strides,
            "c_transformer_d_model: %d" % args.c_transformer_d_model,
            "c_transformer_heads: %d" % args.c_transformer_heads,
            "c_transformer_layers: %d" % args.c_transformer_layers,
            "c_transformer_ffn_multiplier: %d"
            % args.c_transformer_ffn_multiplier,
        ])
    if args.model_arch == "HSE":
        lines.extend([
            "hse_variable_length: true",
            "hse_patch_size_l: %d" % args.hse_patch_size_l,
            "hse_patch_size_c: %d" % args.hse_patch_size_c,
            "hse_num_patches: %d" % args.hse_num_patches,
        ])
    if args.model_arch == "FISHER":
        lines.extend([
            "fisher_baseline: official FISHER",
            "fisher_official_model: true",
            "fisher_size: %s" % args.fisher_size,
            "fisher_hf_model: %s" % args.fisher_hf_model,
            "fisher_variable_length: true",
            "fisher_feature_pooling: band_mean",
            "fisher_freeze_backbone: %s" % bool(args.fisher_freeze_backbone),
            "fisher_stft_window_seconds: %.8g"
            % args.fisher_stft_window_seconds,
            "fisher_stft_hop_seconds: %.8g"
            % args.fisher_stft_hop_seconds,
            "fisher_max_time_frames: %d" % args.fisher_max_time_frames,
        ])
    if args.model_arch == "short_window_adapted_fisher":
        lines.extend([
            "fisher_baseline: short-window adapted-FISHER",
            "fisher_official_model: false",
            "fisher_pretraining_objective: single-channel masked patch MSE",
            "fisher_variable_length: true",
            "fisher_stft_window_seconds: %.8g"
            % args.fisher_stft_window_seconds,
            "fisher_stft_hop_seconds: %.8g"
            % args.fisher_stft_hop_seconds,
            "fisher_freq_max_bins: %d" % args.fisher_freq_max_bins,
            "fisher_target_time_frames: %d"
            % args.fisher_target_time_frames,
            "fisher_patch_freq_size: %d"
            % args.fisher_patch_freq_size,
            "fisher_patch_time_size: %d"
            % args.fisher_patch_time_size,
            "fisher_embed_dim: %d" % args.fisher_embed_dim,
            "fisher_depth: %d" % args.fisher_depth,
            "fisher_heads: %d" % args.fisher_heads,
            "fisher_mlp_ratio: %d" % args.fisher_mlp_ratio,
            "fisher_dropout: %.8g" % args.fisher_dropout,
            "fisher_attention_dropout: %.8g"
            % args.fisher_attention_dropout,
        ])
    return lines


def write_run_info(args, path, extra_lines=None):
    if not getattr(args, "save_logs", True):
        return
    lines = run_core_lines(args)
    if extra_lines:
        lines.extend(extra_lines)
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
