def add_cnn_baseline_arguments(parser):
    group = parser.add_argument_group(
        "WDCNN/QCNN/SimpleCNN baseline configuration"
    )
    group.add_argument(
        "--cnn_baseline_input_len",
        type=int,
        default=2048,
        help=(
            "CNN baseline input length. Short samples are resampled and long "
            "samples are truncated to this length."
        ),
    )
    group.add_argument(
        "--cnn_baseline_embedding_dim",
        type=int,
        default=100,
        help="CNN baseline feature dimension before the classifier.",
    )
    group.add_argument(
        "--cnn_baseline_pool_bins",
        type=int,
        default=0,
        help=(
            "Optional adaptive average-pooling output length before the "
            "CNN feature projector. Use 0 to preserve legacy flattening."
        ),
    )
    group.add_argument(
        "--cnn_baseline_input_representation",
        choices=["time", "global_fft", "patch_fft", "stft"],
        default="time",
        help="Input representation used by the CNN backbone.",
    )
    group.add_argument(
        "--cnn_patch_fft_bins_per_patch",
        type=int,
        default=32,
        help="Non-DC local FFT bins retained from each physical-time patch.",
    )
