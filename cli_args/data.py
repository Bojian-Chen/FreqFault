def add_data_arguments(parser):
    group = parser.add_argument_group("data preprocessing and augmentation")
    group.add_argument(
        "--input_length_mode",
        choices=["auto", "preserve", "resample", "truncate"],
        default="auto",
        help=(
            "Raw time-length preprocessing before time/FFT/STFT conversion. "
            "auto keeps the architecture's existing behavior; preserve keeps "
            "all points; resample interpolates to input_target_len; truncate "
            "keeps the first input_target_len points."
        ),
    )
    group.add_argument(
        "--input_target_len",
        type=int,
        default=0,
        help=(
            "Target point count for explicit resample/truncate input length "
            "modes. Use 0 with auto/preserve."
        ),
    )
    normalize_choices = [
        "none",
        "sample_zscore",
        "sample_minmax",
        "train_zscore",
        "train_minmax",
    ]
    group.add_argument(
        "--data_normalize",
        choices=normalize_choices,
        default="none",
        help=(
            "Default normalization mode. time/frequency branches can override "
            "this with --time_data_normalize and --freq_data_normalize."
        ),
    )
    group.add_argument(
        "--time_data_normalize",
        choices=["inherit"] + normalize_choices,
        default="none",
        help=(
            "Time-branch normalization mode. inherit uses --data_normalize."
        ),
    )
    group.add_argument(
        "--freq_data_normalize",
        choices=["inherit"] + normalize_choices,
        default="none",
        help=(
            "Frequency-branch normalization mode. inherit uses --data_normalize."
        ),
    )
    group.add_argument(
        "--freq_fft_source_normalize",
        choices=["inherit"] + normalize_choices,
        default="none",
        help=(
            "Frequency-branch source normalization before FFT. inherit uses "
            "--data_normalize; freq_data_normalize still applies after FFT "
            "magnitude extraction."
        ),
    )
    group.add_argument(
        "--augment_methods",
        nargs="*",
        default=[],
        choices=["jitter", "scale", "shift"],
        help="Train-split augmentations. Empty means no augmentation.",
    )
    group.add_argument(
        "--augment_jitter_std",
        type=float,
        default=0.1,
        help="Train augmentation and single-modal contrastive views: Gaussian noise std.",
    )
    group.add_argument(
        "--augment_scale_std",
        type=float,
        default=0.1,
        help="Train augmentation and contrastive views: multiplicative scale std.",
    )
    group.add_argument(
        "--augment_shift_ratio",
        type=float,
        default=0.1,
        help="Train augmentation and time_only contrastive views: max time shift ratio.",
    )
    group.add_argument(
        "--augment_probability",
        type=float,
        default=0.5,
        help="Probability for each selected train-split data augmentation.",
    )
