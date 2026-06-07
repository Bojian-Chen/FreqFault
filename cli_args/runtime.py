def add_runtime_arguments(parser):
    checkpoint_group = parser.add_argument_group("checkpoint and output configuration")
    checkpoint_group.add_argument(
        "--pretrained_path",
        type=str,
        default="",
    )
    checkpoint_group.add_argument(
        "--pretrained_run",
        type=str,
        default="",
        help=(
            "Run name under output_dir/model_arch used to resolve a pretraining "
            "checkpoint without passing the full path."
        ),
    )
    checkpoint_group.add_argument(
        "--pretrained_checkpoint",
        type=str,
        default="best",
        help="Checkpoint selector for --pretrained_run: best, latest, or epoch:N.",
    )
    checkpoint_group.add_argument("--output_dir", type=str, default="log")
    checkpoint_group.add_argument(
        "--output_run_dir",
        type=str,
        default="",
        help=(
            "Exact run directory to reuse for outputs. When set, this takes "
            "precedence over output_dir, model_arch, run_name, and hash-based "
            "directory generation."
        ),
    )
    checkpoint_group.add_argument(
        "--run_name",
        type=str,
        default="",
        help=(
            "Short human-readable run directory prefix. The final directory is "
            "run_name plus a short hash under output_dir/model_arch."
        ),
    )
    checkpoint_group.add_argument(
        "--fixed_run_name",
        "--fixed-run-name",
        dest="fixed_run_name",
        action="store_true",
        default=False,
        help=(
            "Use run_name (or the sweep experiment name) as the exact run "
            "directory name without appending a hash. Existing directories "
            "are reused."
        ),
    )
    checkpoint_group.add_argument(
        "--finetune_dataset_subdirs",
        "--finetune-dataset-subdirs",
        dest="finetune_dataset_subdirs",
        action="store_true",
        default=False,
        help=(
            "Always save fine-tuning results under finetune/<dataset>/, "
            "including runs that contain only one fine-tuning dataset."
        ),
    )
    checkpoint_group.add_argument(
        "--save_logs",
        "--save-logs",
        dest="save_logs",
        action="store_true",
        default=True,
        help="Save all run artifacts, including text logs, summaries, results, and checkpoints.",
    )
    checkpoint_group.add_argument(
        "--no_save_logs",
        "--no-save-logs",
        dest="save_logs",
        action="store_false",
        help="Disable all run artifact saving, including checkpoints.",
    )

    runtime_group = parser.add_argument_group("runtime configuration")
    runtime_group.add_argument("--seed", type=int, default=42)
    runtime_group.add_argument("--device", type=str, default="auto")
    runtime_group.add_argument(
        "--devices",
        type=str,
        default="",
        help=(
            "Comma-separated CUDA device ids. Use one id for single GPU, "
            "or multiple ids to launch single-node DDP, e.g. 0,1."
        ),
    )
    runtime_group.add_argument("--master_addr", type=str, default="127.0.0.1")
    runtime_group.add_argument("--master_port", type=int, default=29500)
    runtime_group.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
    )

    debug_group = parser.add_argument_group("debugging shortcuts")
    debug_group.add_argument(
        "--limit_train_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )
    debug_group.add_argument(
        "--limit_val_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )
    debug_group.add_argument(
        "--limit_test_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )
