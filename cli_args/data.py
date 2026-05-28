def add_data_arguments(parser):
    group = parser.add_argument_group("data preprocessing and augmentation")
    group.add_argument(
        "--data_normalize",
        choices=[
            "none",
            "sample_zscore",
            "sample_minmax",
            "train_zscore",
            "train_minmax",
        ],
        default="sample_zscore",
        help=(
            "Normalization mode: none, per-sample z-score, per-sample min-max, "
            "train-set z-score, or train-set min-max."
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
        default=0.01,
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
        default=0.05,
        help="Train augmentation and time_only contrastive views: max time shift ratio.",
    )
    group.add_argument(
        "--augment_probability",
        type=float,
        default=0.5,
        help="Probability for each selected train-split data augmentation.",
    )
