def add_c_transformer_arguments(parser):
    group = parser.add_argument_group("C-Transformer configuration")
    group.add_argument("--c_transformer_input_len", type=int, default=2048)
    group.add_argument(
        "--c_transformer_cnn_channels",
        type=str,
        default="8,16,32",
        help="Comma-separated output channels for the CNN tokenization layers.",
    )
    group.add_argument(
        "--c_transformer_kernel_sizes",
        type=str,
        default="15,7,3",
        help="Comma-separated kernel sizes for the CNN tokenization layers.",
    )
    group.add_argument(
        "--c_transformer_strides",
        type=str,
        default="4,2,4",
        help="Comma-separated strides for the CNN tokenization layers.",
    )
    group.add_argument("--c_transformer_d_model", type=int, default=64)
    group.add_argument("--c_transformer_heads", type=int, default=4)
    group.add_argument("--c_transformer_layers", type=int, default=2)
    group.add_argument("--c_transformer_ffn_multiplier", type=int, default=2)
