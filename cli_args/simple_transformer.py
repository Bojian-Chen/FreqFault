def add_simple_transformer_arguments(parser):
    group = parser.add_argument_group("SimpleTransformer configuration")
    group.add_argument("--simple_transformer_patch_size", type=int, default=64)
    group.add_argument("--simple_transformer_d_model", type=int, default=64)
    group.add_argument("--simple_transformer_heads", type=int, default=4)
    group.add_argument("--simple_transformer_layers", type=int, default=2)
    group.add_argument(
        "--simple_transformer_ffn_multiplier",
        type=int,
        default=2,
    )
