def add_hse_arguments(parser):
    group = parser.add_argument_group("HSE tokenizer configuration")
    group.add_argument("--hse_patch_size_l", type=int, default=128)
    group.add_argument("--hse_patch_size_c", type=int, default=3)
    group.add_argument("--hse_num_patches", type=int, default=32)
