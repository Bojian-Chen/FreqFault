def gpt4ts_patch_count(seq_len, patch_size, stride):
    seq_len = int(seq_len)
    patch_size = int(patch_size)
    stride = int(stride)
    padded_len = seq_len + stride
    if padded_len < patch_size:
        raise ValueError(
            "GPT4TS padded input length (%d) is smaller than patch_size (%d)"
            % (padded_len, patch_size)
        )
    return (padded_len - patch_size) // stride + 1


def add_gpt4ts_arguments(parser):
    group = parser.add_argument_group("GPT4TS baseline configuration")
    group.add_argument(
        "--gpt4ts_hf_model",
        type=str,
        default="gpt2",
        help="Hugging Face GPT-2 checkpoint used by GPT4TS.",
    )
    group.add_argument(
        "--gpt4ts_patch_size",
        type=int,
        default=64,
        help="Raw time points and all channels included in each GPT4TS patch.",
    )
    group.add_argument(
        "--gpt4ts_stride",
        type=int,
        default=64,
        help="Stride between adjacent GPT4TS patches.",
    )
    group.add_argument(
        "--gpt4ts_layers",
        type=int,
        default=6,
        help="Number of leading pretrained GPT-2 blocks retained.",
    )
    group.add_argument(
        "--gpt4ts_local_files_only",
        action="store_true",
        default=False,
        help="Load GPT-2 only from the local Hugging Face cache.",
    )
