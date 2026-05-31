import argparse


def add_time_frequency_arguments(parser):
    group = parser.add_argument_group("time/frequency branch configuration")
    group.add_argument(
        "--time_frequency_embed_dim",
        type=int,
        default=128,
        help=(
            "time_only/freq_only/timefreq: override Transformer embedding "
            "dimension. Use 0 for the model-size default."
        ),
    )
    group.add_argument(
        "--time_frequency_heads",
        type=int,
        default=4,
        help=(
            "time_only/freq_only/timefreq: override Transformer attention "
            "heads. Use 0 for the model-size default."
        ),
    )
    group.add_argument(
        "--time_patch_seconds",
        type=float,
        default=0.00625,
        help=(
            "time_only/timefreq: physical duration of each time-domain token "
            "before patch-internal aggregation."
        ),
    )
    group.add_argument(
        "--time_patch_attention",
        choices=["lipm_mhsa", "mha"],
        default="mha",
        help=(
            "time_only/timefreq: intra-patch attention used to aggregate raw "
            "time points. lipm_mhsa uses emb_token self-attention with "
            "IrregularRoPE; mha uses manual learnable-query multi-head attention."
        ),
    )
    group.add_argument(
        "--time_transformer_layers",
        type=int,
        default=4,
        help="time_only/timefreq: number of Transformer layers in the time branch.",
    )
    group.add_argument(
        "--freq_tokenizer",
        choices=["global_fft", "patch_fft", "fft_patch_conv"],
        default="fft_patch_conv",
        help=(
            "freq_only/timefreq: frequency tokenizer mode. global_fft keeps the "
            "existing one-global-FFT-bin-per-token path; patch_fft builds "
            "frequency patch tokens from physical-time local FFTs; "
            "fft_patch_conv builds fixed-bin patches from a global FFT with Conv1d."
        ),
    )
    group.add_argument(
        "--freq_max_bins",
        type=int,
        default=600,
        help=(
            "freq_only/timefreq: keep the first N non-DC FFT bins. "
            "Use 0 to keep all non-DC bins in each batch."
        ),
    )
    group.add_argument(
        "--freq_transformer_layers",
        type=int,
        default=4,
        help="freq_only/timefreq: number of Transformer layers in the frequency branch.",
    )
    group.add_argument(
        "--freq_patch_size",
        type=int,
        default=16,
        help=(
            "fft_patch_conv only: fixed number of non-DC FFT bins per frequency "
            "patch. Conv1d uses kernel_size=stride=freq_patch_size."
        ),
    )
    group.add_argument(
        "--freq_bin_dropout",
        type=float,
        default=0.05,
        help=(
            "freq_only/stft_vit contrastive augmentation: probability of dropping "
            "frequency bins."
        ),
    )
    group.add_argument(
        "--fft_device",
        choices=["cpu", "gpu"],
        default="cpu",
        help=(
            "Where to compute FFT magnitude for freq_only/timefreq inputs. "
            "cpu keeps the existing DataLoader transform path; gpu computes "
            "batched FFT after moving each batch to the training device."
        ),
    )
    group.add_argument(
        "--patch_fft_window",
        choices=["rect", "hann"],
        default="rect",
        help="patch_fft only: window applied before each local rFFT.",
    )
    group.add_argument(
        "--patch_fft_log_magnitude",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Deprecated compatibility flag. FFT magnitudes are scaled by their "
            "FFT length and left on the linear magnitude scale."
        ),
    )
    group.add_argument(
        "--patch_fft_num_queries",
        type=int,
        default=1,
        help=(
            "patch_fft only: number of learnable query tokens used to aggregate "
            "local frequency-bin tokens inside each time patch."
        ),
    )
