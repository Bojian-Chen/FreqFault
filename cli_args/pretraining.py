import argparse


def add_pretraining_arguments(parser):
    group = parser.add_argument_group("pretraining objective configuration")
    group.add_argument(
        "--contrastive_projection_dim",
        type=int,
        default=0,
        help=(
            "Contrastive only: output dimension of projection heads. "
            "Use 0 for the model-size default on non-TimeFreq models; "
            "TimeFreq requires an explicit positive value."
        ),
    )
    group.add_argument(
        "--contrastive_temperature",
        type=float,
        default=0.07,
        help="Contrastive only: NT-Xent temperature.",
    )
    group.add_argument(
        "--contrastive_diff_sr_negatives",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Contrastive only: when enabled, only samples with different inferred "
            "sample rates are used as batch negatives. The positive pair remains "
            "each sample's two views."
        ),
    )
    group.add_argument(
        "--time_self_contrast_weight",
        type=float,
        default=1.0,
        help=(
            "timefreq contrastive only: weight for time-branch self-contrast "
            "using time-shift views. Use 0 to disable."
        ),
    )
    group.add_argument(
        "--freq_self_contrast_weight",
        type=float,
        default=1.0,
        help=(
            "timefreq contrastive only: weight for frequency-branch self-contrast "
            "using scale views. Use 0 to disable."
        ),
    )
    group.add_argument(
        "--pretrain_method",
        choices=["mae", "contrastive", "contrastcluster", "time_fft_recon"],
        default="contrastive",
        help=(
            "Pretraining objective. MAE supports unifault/time_only/freq_only/"
            "stft_vit/short_window_adapted_fisher; "
            "timefreq supports contrastive only; TF-ProFM supports contrastcluster; "
            "time_fft_recon supports time_only."
        ),
    )
    group.add_argument(
        "--time_fft_recon_bins",
        type=int,
        default=0,
        help=(
            "time_fft_recon only: fixed number of DC-inclusive rFFT magnitude "
            "bins to reconstruct. Use 0 to infer the full rFFT length from the "
            "maximum native input length and use padding instead of default truncation."
        ),
    )
    group.add_argument(
        "--mae_mask_ratio",
        type=float,
        default=0.5,
        help="MAE only: fraction of valid tokens/patches to mask.",
    )
    group.add_argument(
        "--mae_decoder_embed_dim",
        type=int,
        default=128,
        help="MAE only: decoder embedding dimension.",
    )
    group.add_argument(
        "--mae_decoder_depth",
        type=int,
        default=2,
        help="MAE only: number of decoder Transformer layers.",
    )
    group.add_argument(
        "--mae_decoder_heads",
        type=int,
        default=4,
        help="MAE only: number of decoder attention heads.",
    )
