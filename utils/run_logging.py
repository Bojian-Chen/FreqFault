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
        "precision: %s" % args.precision,
        "pretrain_batch_size: %d" % args.pretrain_batch_size,
        "finetune_batch_size: %d" % args.finetune_batch_size,
        "eval_batch_size: %d" % int(getattr(args, "eval_batch_size", 0)),
        "projection_dim: %d" % args.projection_dim,
        "window_seconds: %.8g" % args.window_seconds,
    ]
    if args.model_arch in ["time_only", "timefreq"]:
        lines.append("time_patch_seconds: %.8g" % args.time_patch_seconds)
        lines.append("time_transformer_layers: %d" % args.time_transformer_layers)
    if args.model_arch in ["freq_only", "timefreq"]:
        lines.append("max_freq_bins: %d" % args.max_freq_bins)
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
        lines.append("target_seq_len_unifault: %d" % args.target_seq_len_unifault)
    return lines


def write_run_info(args, path, extra_lines=None):
    lines = run_core_lines(args)
    if extra_lines:
        lines.extend(extra_lines)
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
