from cli_args.c_transformer import add_c_transformer_arguments
from cli_args.cnn_baselines import add_cnn_baseline_arguments
from cli_args.fisher import add_fisher_arguments
from cli_args.gpt4ts import add_gpt4ts_arguments
from cli_args.hse import add_hse_arguments
from cli_args.lstm_baseline import add_lstm_baseline_arguments
from cli_args.moment_baseline import add_moment_arguments
from cli_args.simple_transformer import add_simple_transformer_arguments
from cli_args.stft_vit import add_stft_vit_arguments
from cli_args.tf_profm import add_tf_profm_arguments
from cli_args.time_frequency import add_time_frequency_arguments
from cli_args.unifault import add_unifault_arguments


def add_model_arguments(parser):
    group = parser.add_argument_group("backbone model configuration")
    group.add_argument(
        "--model_size",
        choices=["tiny", "small", "base"],
        default="tiny",
        help="Preset for embed_dim/heads/depth/default contrastive projection size.",
    )
    group.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout used by Transformer encoders, classifiers, and MAE decoders.",
    )
    group.add_argument(
        "--window_seconds",
        type=float,
        default=0.1,
        help=(
            "Physical duration in seconds represented by each sample. Used by "
            "time_only/timefreq frequency coordinates and stft_vit sample-rate inference."
        ),
    )

    add_unifault_arguments(parser)
    add_gpt4ts_arguments(parser)
    add_time_frequency_arguments(parser)
    add_stft_vit_arguments(parser)
    add_tf_profm_arguments(parser)
    add_cnn_baseline_arguments(parser)
    add_lstm_baseline_arguments(parser)
    add_moment_arguments(parser)
    add_c_transformer_arguments(parser)
    add_simple_transformer_arguments(parser)
    add_hse_arguments(parser)
    add_fisher_arguments(parser)
