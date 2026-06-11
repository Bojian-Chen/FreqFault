def add_fisher_arguments(parser):
    group = parser.add_argument_group(
        "short-window adapted-FISHER configuration"
    )
    group.add_argument(
        "--fisher_stft_window_seconds",
        type=float,
        default=0.025,
    )
    group.add_argument(
        "--fisher_stft_hop_seconds",
        type=float,
        default=0.005,
    )
    group.add_argument("--fisher_freq_max_bins", type=int, default=600)
    group.add_argument("--fisher_target_time_frames", type=int, default=16)
    group.add_argument("--fisher_patch_freq_size", type=int, default=16)
    group.add_argument("--fisher_patch_time_size", type=int, default=4)
    group.add_argument("--fisher_embed_dim", type=int, default=128)
    group.add_argument("--fisher_depth", type=int, default=4)
    group.add_argument("--fisher_heads", type=int, default=4)
    group.add_argument("--fisher_mlp_ratio", type=int, default=4)
    group.add_argument("--fisher_dropout", type=float, default=0.1)
    group.add_argument(
        "--fisher_attention_dropout",
        type=float,
        default=0.1,
    )
