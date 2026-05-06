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
        "finetune_task: %s" % getattr(args, "finetune_task", "classification"),
        "mae_mask_ratio: %.8g" % float(getattr(args, "mae_mask_ratio", 0.0)),
        "mae_decoder_embed_dim: %d" % int(getattr(args, "mae_decoder_embed_dim", 0)),
        "mae_decoder_depth: %d" % int(getattr(args, "mae_decoder_depth", 0)),
        "mae_decoder_heads: %d" % int(getattr(args, "mae_decoder_heads", 0)),
        "precision: %s" % args.precision,
        "pretrain_batch_size: %d" % args.pretrain_batch_size,
        "finetune_batch_size: %d" % args.finetune_batch_size,
        "eval_batch_size: %d" % int(getattr(args, "eval_batch_size", 0)),
        "contrastive_projection_dim: %d" % args.contrastive_projection_dim,
        "window_seconds: %.8g" % args.window_seconds,
    ]
    if args.model_arch == "time_only":
        lines.append("time_patch_seconds: %.8g" % args.time_patch_seconds)
        lines.append(
            "time_patch_aggregation: %s"
            % getattr(args, "time_patch_aggregation", "rbf")
        )
        lines.append("time_transformer_layers: %d" % args.time_transformer_layers)
    if args.model_arch == "timefreq":
        lines.append("timefreq_patch_seconds: %.8g" % args.timefreq_patch_seconds)
        lines.append(
            "timefreq_patch_stride_seconds: %.8g"
            % args.timefreq_patch_stride_seconds
        )
        lines.append("timefreq_freq_max_hz: %.8g" % args.timefreq_freq_max_hz)
        lines.append("timefreq_freq_bins: %d" % args.timefreq_freq_bins)
        lines.append(
            "time_patch_aggregation: %s"
            % getattr(args, "time_patch_aggregation", "attention")
        )
        lines.append("time_transformer_layers: %d" % args.time_transformer_layers)
        lines.append("freq_transformer_layers: %d" % args.freq_transformer_layers)
        lines.append("contrastive_target: sample_level_time_frequency")
    if args.model_arch == "freq_only":
        lines.append("freq_max_bins: %d" % args.freq_max_bins)
        lines.append("freq_transformer_layers: %d" % args.freq_transformer_layers)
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
    if getattr(args, "finetune_task", "classification") == "anomaly_detection":
        lines.append("ad_scorer: %s" % getattr(args, "ad_scorer", "mahalanobis"))
        lines.append("ad_knn_k: %d" % int(getattr(args, "ad_knn_k", 1)))
        lines.append("ad_normal_label: %d" % int(getattr(args, "ad_normal_label", 0)))
        lines.append("ad_threshold: %s" % getattr(args, "ad_threshold", "best_f1"))
        lines.append("ad_quantile: %.8g" % float(getattr(args, "ad_quantile", 0.99)))
        lines.append("ad_covariance_reg: %.8g" % float(getattr(args, "ad_covariance_reg", 1e-4)))
    return lines


def write_run_info(args, path, extra_lines=None):
    lines = run_core_lines(args)
    if extra_lines:
        lines.extend(extra_lines)
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
