import argparse


MOMENT_HF_MODELS = {
    "small": "AutonLab/MOMENT-1-small",
    "base": "AutonLab/MOMENT-1-base",
}


def resolve_moment_hf_model(model_size, configured_model):
    configured_model = str(configured_model).strip()
    if configured_model and configured_model.lower() != "auto":
        return configured_model
    model_size = str(model_size)
    if model_size not in MOMENT_HF_MODELS:
        raise ValueError(
            "MOMENT model_size must be small or base when "
            "moment_hf_model=auto"
        )
    return MOMENT_HF_MODELS[model_size]


def add_moment_arguments(parser):
    group = parser.add_argument_group("MOMENT pretrained baseline configuration")
    group.add_argument(
        "--moment_hf_model",
        type=str,
        default="auto",
        help=(
            "Hugging Face checkpoint used by MOMENT. auto maps model_size "
            "small/base to AutonLab/MOMENT-1-small/base."
        ),
    )
    group.add_argument(
        "--moment_input_len",
        type=int,
        default=512,
        help="MOMENT checkpoint input length. Official checkpoints use 512.",
    )
    group.add_argument(
        "--moment_freeze_backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze MOMENT patch embedding and Transformer encoder.",
    )
    group.add_argument(
        "--moment_gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing in the MOMENT Transformer encoder.",
    )
    group.add_argument(
        "--moment_local_files_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load the MOMENT checkpoint only from the local Hugging Face cache.",
    )
