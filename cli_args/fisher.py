def add_fisher_arguments(parser):
    group = parser.add_argument_group(
        "FISHER configuration"
    )
    group.add_argument(
        "--fisher_size",
        choices=["tiny", "mini", "small"],
        default="tiny",
        help=(
            "Official FISHER checkpoint size. Used to resolve fisher_hf_model "
            "when fisher_hf_model is empty."
        ),
    )
    group.add_argument(
        "--fisher_hf_model",
        type=str,
        default="",
        help=(
            "Hugging Face repo id for official FISHER. If empty, it is "
            "resolved from model_size for model_arch=FISHER."
        ),
    )
    group.add_argument(
        "--fisher_freeze_backbone",
        action="store_true",
        default=True,
        help="Freeze official FISHER parameters during linear fine-tuning.",
    )
    group.add_argument(
        "--fisher_train_backbone",
        dest="fisher_freeze_backbone",
        action="store_false",
        help="Allow official FISHER parameters to update during fine-tuning.",
    )
    group.add_argument(
        "--fisher_max_time_frames",
        type=int,
        default=1024,
        help="Maximum STFT time frames passed to official FISHER.",
    )
    group.add_argument(
        "--fisher_spec_mean",
        type=float,
        default=-3.017344307886898,
        help="Mean used by official FISHER log-spectrogram normalization.",
    )
    group.add_argument(
        "--fisher_spec_std",
        type=float,
        default=2.1531635155379805,
        help="Std used by official FISHER log-spectrogram normalization.",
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


def resolve_fisher_hf_model(fisher_size, fisher_hf_model):
    if str(fisher_hf_model).strip():
        return str(fisher_hf_model).strip()
    model_map = {
        "tiny": "jiangab/FISHER-tiny-0723",
        "mini": "jiangab/FISHER-mini-0723",
        "small": "jiangab/FISHER-small-0723",
    }
    if fisher_size not in model_map:
        raise ValueError(
            "fisher_size must be tiny, mini, or small for model_arch=FISHER"
        )
    return model_map[fisher_size]


def fisher_size_config(fisher_size):
    configs = {
        "tiny": {"embed_dim": 192, "heads": 3, "depth": 12},
        "mini": {"embed_dim": 256, "heads": 4, "depth": 12},
        "small": {"embed_dim": 384, "heads": 6, "depth": 12},
    }
    if fisher_size not in configs:
        raise ValueError("fisher_size must be tiny, mini, or small")
    return configs[fisher_size]
