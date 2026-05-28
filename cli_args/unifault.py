def add_unifault_arguments(parser):
    group = parser.add_argument_group("UniFault model configuration")
    group.add_argument(
        "--unifault_resample_len",
        type=int,
        default=1024,
        help="UniFault only: resample each input sample to this length before patching.",
    )
    group.add_argument(
        "--unifault_patch_size",
        type=int,
        default=64,
        help=(
            "UniFault only: number of resampled time points in each non-overlapping "
            "UniFault patch."
        ),
    )

