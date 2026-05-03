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
    if args.model_arch in ["time_only", "timefreq"]:
        lines.append("time_patch_seconds: %.8g" % args.time_patch_seconds)
        lines.append("time_transformer_layers: %d" % args.time_transformer_layers)
    if args.model_arch in ["freq_only", "timefreq"]:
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
    return lines


def write_run_info(args, path, extra_lines=None):
    lines = run_core_lines(args)
    if extra_lines:
        lines.extend(extra_lines)
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
