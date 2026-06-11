def add_lstm_baseline_arguments(parser):
    group = parser.add_argument_group("LSTM baseline configuration")
    group.add_argument("--lstm_input_len", type=int, default=2048)
    group.add_argument("--lstm_patch_len", type=int, default=256)
    group.add_argument("--lstm_num_patches", type=int, default=16)
    group.add_argument("--lstm_d_model", type=int, default=256)
    group.add_argument("--lstm_layers", type=int, default=3)
    group.add_argument("--lstm_feature_dim", type=int, default=4096)
    group.add_argument("--lstm_head_hidden", type=int, default=256)
    group.add_argument(
        "--lstm_activation",
        choices=["relu", "gelu"],
        default="relu",
    )
