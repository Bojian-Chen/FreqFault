import argparse


def add_optimization_arguments(parser):
    group = parser.add_argument_group("optimization and dataloader configuration")
    group.add_argument("--pretrain_batch_size", type=int, default=128)
    group.add_argument("--finetune_batch_size", type=int, default=64)
    group.add_argument(
        "--eval_batch_size",
        type=int,
        default=512,
        help=(
            "Batch size for fine-tuning val/test. Use 0 to reuse "
            "finetune_batch_size."
        ),
    )
    group.add_argument("--pretrain_epochs", type=int, default=5)
    group.add_argument("--finetune_epochs", type=int, default=200)
    group.add_argument(
        "--finetune_method",
        choices=["train", "knn"],
        default="train",
        help=(
            "Fine-tuning classifier: train optimizes the neural classifier; "
            "knn skips training and uses validation features as the reference set."
        ),
    )
    group.add_argument(
        "--knn_neighbors",
        type=int,
        default=5,
        help="Number of neighbors for --finetune_method knn.",
    )
    group.add_argument(
        "--knn_reference_split",
        choices=["val", "train"],
        default="val",
        help=(
            "Reference split for --finetune_method knn. Use train together "
            "with --finetune_shot K to read train_<K>shot."
        ),
    )
    group.add_argument(
        "--knn_feature_space",
        choices=["backbone", "projector"],
        default="backbone",
        help=(
            "Feature source for --finetune_method knn. backbone uses the "
            "normal fine-tuning feature before classifier; projector uses "
            "pretraining projection-head outputs when the model supports it."
        ),
    )
    group.add_argument(
        "--pretrain_train_subset_ratio",
        type=float,
        default=1.0,
        help=(
            "Use a fixed random fraction of the pretraining train split. Values in "
            "(0, 1) select a subset; 1.0 uses all samples."
        ),
    )
    group.add_argument(
        "--pretrain_val_subset_ratio",
        type=float,
        default=1.0,
        help=(
            "Use a fixed random fraction of the pretraining validation split. Values in "
            "(0, 1) select a subset; 1.0 uses all samples."
        ),
    )
    group.add_argument(
        "--finetune_val_subset_ratio",
        type=float,
        default=0.5,
        help=(
            "Use a fixed class-balanced fraction of validation samples during "
            "fine-tuning. Values in (0, 1) select a subset; 1.0 uses all samples."
        ),
    )
    group.add_argument(
        "--finetune_test_subset_ratio",
        type=float,
        default=1.0,
        help=(
            "Use a fixed class-balanced fraction of test samples during "
            "fine-tuning. Values in (0, 1) select a subset; 1.0 uses all samples."
        ),
    )
    group.add_argument(
        "--pretrain_subset_ratio",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--pretrain_subset_size",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--finetune_val_subset_size",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--finetune_test_subset_size",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Pretraining learning rate.",
    )
    group.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Pretraining weight decay.",
    )
    group.add_argument(
        "--finetune_lr",
        type=float,
        default=1e-3,
        help="Fine-tuning learning rate.",
    )
    group.add_argument(
        "--finetune_backbone_lr_scale",
        type=float,
        default=1.0,
        help=(
            "Backbone learning-rate multiplier during fine-tuning. The "
            "classifier head continues to use finetune_lr."
        ),
    )
    group.add_argument(
        "--finetune_weight_decay",
        type=float,
        default=1e-5,
        help="Fine-tuning weight decay.",
    )
    group.add_argument("--num_workers", type=int, default=4)
    group.add_argument(
        "--parquet_num_workers",
        type=int,
        default=2,
        help=(
            "DataLoader workers for parquet files. Default 0 is memory-safe; "
            "increase to 2-4 if parquet input is the bottleneck and RAM is sufficient."
        ),
    )
    group.add_argument(
        "--parquet_cache_row_groups",
        type=int,
        default=2,
        help=(
            "Number of parquet row groups cached per dataset worker. Higher values "
            "can speed shuffled parquet reads but use more RAM."
        ),
    )
    group.add_argument(
        "--lr_scheduler",
        choices=["none", "cosine_warmup"],
        default="cosine_warmup",
        help="Pretraining scheduler. Fine-tuning uses a fixed learning rate.",
    )
    group.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Pretraining warmup ratio used by cosine warmup scheduler.",
    )
    group.add_argument(
        "--gradient_clip_val",
        type=float,
        default=1.0,
        help="Gradient norm clipping value. Use 0 to disable.",
    )
    group.add_argument(
        "--early_stopping_patience",
        type=int,
        default=20,
        help="Fine-tuning early stopping patience in validation checks. Use 0 to disable.",
    )
    group.add_argument(
        "--train_acc_patience_before_val",
        type=int,
        default=5,
        help=(
            "Fine-tuning: run validation every epoch only after train accuracy has "
            "not improved for this many epochs. Use 0 to validate every epoch."
        ),
    )
