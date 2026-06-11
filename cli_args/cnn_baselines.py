def add_cnn_baseline_arguments(parser):
    group = parser.add_argument_group("WDCNN/QCNN baseline configuration")
    group.add_argument(
        "--cnn_baseline_input_len",
        type=int,
        default=2048,
        help=(
            "WDCNN/QCNN input length. Short samples are resampled and long "
            "samples are truncated to this length."
        ),
    )
    group.add_argument(
        "--cnn_baseline_embedding_dim",
        type=int,
        default=100,
        help="WDCNN/QCNN feature dimension before the classifier.",
    )
