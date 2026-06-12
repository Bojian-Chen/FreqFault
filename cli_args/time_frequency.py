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
            "IrregularRoPE; mha uses additive time encoding plus learnable-query "
            "multi-head cross-attention."
        ),
    )
    group.add_argument(
        "--time_transformer_layers",
        type=int,
        default=4,
        help="time_only/timefreq: number of Transformer layers in the time branch.",
    )
    group.add_argument(
        "--timefreq_fusion",
        choices=["concat", "learned_gate"],
        default="concat",
        help=(
            "timefreq fine-tuning fusion. concat preserves the existing "
            "concatenation classifier; learned_gate learns sample-wise "
            "softmax weights for adapted time/frequency features."
        ),
    )
    group.add_argument(
        "--freq_tokenizer",
        choices=["global_fft", "patch_fft", "fft_patch_conv"],
        default="global_fft",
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
        default=800,
        help=(
            "freq_only/timefreq: keep the first N non-DC FFT bins. "
            "Use 0 to keep all non-DC bins in each batch."
        ),
    )
    group.add_argument(
        "--freq_tail_stats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "timefreq/global_fft: encode statistics of FFT bins truncated by "
            "freq_max_bins and add them to the frequency feature through a "
            "gated residual. Use --no-freq_tail_stats to disable."
        ),
    )
    group.add_argument(
        "--freq_transformer_layers",
        type=int,
        default=4,
        help="freq_only/timefreq: number of Transformer layers in the frequency branch.",
    )
    group.add_argument(
        "--freq_position_encoding",
        choices=[
            "additive_log_sincos",
            "sequence_sincos",
            "none",
            "harmonic_pope",
        ],
        default="harmonic_pope",
        help=(
            "Frequency position handling. additive_log_sincos adds physical "
            "log-frequency sin/cos embeddings to global FFT bin tokens; "
            "sequence_sincos adds ordinary 1-based token-index sin/cos "
            "embeddings to global FFT bins or fft_patch_conv patches; "
            "harmonic_pope moves physical-frequency information into global "
            "FFT attention through RoPE and harmonic-aware pairwise bias."
        ),
    )
    group.add_argument(
        "--freq_pope_harmonics",
        type=str,
        default="2,3,4,5",
        help=(
            "harmonic_pope only: comma-separated harmonic ratios used to build "
            "pairwise log-frequency attention bias."
        ),
    )
    group.add_argument(
        "--freq_pope_sigma",
        type=float,
        default=0.08,
        help="harmonic_pope only: width of harmonic matching in log-ratio space.",
    )
    group.add_argument(
        "--freq_rope_base",
        type=float,
        default=1000.0,
        help="harmonic_pope only: RoPE base for global FFT frequency attention.",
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
        "--freq_patch_include_log_position",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "fft_patch_conv only: concatenate normalized log-frequency "
            "coordinates with FFT magnitudes before Conv1d patch embedding. "
            "Disable for a pure magnitude-patch plus sequence-position ablation."
        ),
    )
    group.add_argument(
        "--freq_patch_projection",
        choices=["conv", "linear"],
        default="conv",
        help=(
            "fft_patch_conv only: project fixed-bin patches with Conv1d or "
            "with Linear after explicit non-overlapping unfolding."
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
