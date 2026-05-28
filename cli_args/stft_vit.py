def add_stft_vit_arguments(parser):
    group = parser.add_argument_group("STFT-ViT model configuration")
    group.add_argument(
        "--stft_window_seconds",
        type=float,
        default=0.01,
        help="stft_vit only: physical STFT window duration in seconds.",
    )
    group.add_argument(
        "--stft_stride_seconds",
        type=float,
        default=0.005,
        help="stft_vit only: physical STFT hop/stride duration in seconds.",
    )
    group.add_argument(
        "--stft_band_edges_hz",
        type=str,
        default="0,1000,2000,4000,8000,12000",
        help=(
            "stft_vit only: comma-separated fixed frequency band edges in Hz. "
            "Bins above the last edge are discarded."
        ),
    )
    group.add_argument(
        "--stft_patch_freq_bins",
        type=int,
        default=4,
        help="stft_vit only: number of STFT frequency bins per ViT patch.",
    )
    group.add_argument(
        "--stft_patch_time_frames",
        type=int,
        default=2,
        help="stft_vit only: number of STFT time frames per ViT patch.",
    )
    group.add_argument(
        "--stft_cls_tokens",
        type=int,
        default=1,
        help="stft_vit only: number of learnable CLS tokens per frequency band.",
    )
    group.add_argument(
        "--stft_transformer_layers",
        type=int,
        default=4,
        help="stft_vit only: number of Transformer layers in each band encoder.",
    )

