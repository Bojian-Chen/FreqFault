import argparse

from trainer.trainer import run
from utils.config import load_yaml_config


def build_parser():
    parser = argparse.ArgumentParser(
        description="PHMFD pretraining and fine-tuning framework."
    )

    # Run mode and reusable config.
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Load defaults from a saved args.yaml file.",
    )
    parser.add_argument(
        "--stage",
        choices=["pretrain", "finetune", "all"],
        default="all",
    )

    # Data paths and dataset selection.
    parser.add_argument(
        "--pretrain_data_dir",
        type=str,
        # default="/data1/Unifault_release_v2/Unifault_release_v2/Unifault_release/dataset",
        default='data/Pretraining/',
        help="Directory containing pretraining dataset folders or direct split files.",
    )
    parser.add_argument(
        "--finetune_data_dir",
        type=str,
        default="data/Finetuning",
        help="Directory containing fine-tuning dataset folders or direct split files.",
    )
    parser.add_argument(
        "--pretrain_data_ids",
        nargs="*",
        # default=['CWRU', 'FEMTO', 'XJTUSY', 'UO', 'PU', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'HITSM_SpectraQuest', 'HITSM_self_built', "M01", "M02", "M03"],
        # default=['CWRU', 'FEMTO', 'HITSM_self_built', 'HITSM_SpectraQuest', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'PU', 'TORINO_FD', 'UO', 'XJTUSY','mixed'],
        # default=['CWRU', 'FEMTO', 'HITSM_self_built', 'HITSM_SpectraQuest', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'PU', 'TORINO_FD', 'UO', 'XJTUSY'],
        # default=['CWRU_12k','CWRU_48K', 'DIRG', 'XJTU', 'Ottawa19', 'Ottawa23', 'JNU','FEMTO','SEU','HUST24'],
        default=['CWRU_12k','CWRU_48k', 'DIRG', 'XJTU','SEU', 'HUST24', 'FEMTO'],
        help="Dataset folders under pretrain_data_dir. Empty means auto-detect all.",
    )
    parser.add_argument(
        "--finetune_data_ids",
        nargs="*",
        default=['PU'],
        help="Dataset folders under finetune_data_dir. Empty means auto-detect all.",
    )
    parser.add_argument(
        "--target_seq_len",
        type=int,
        default=1024,
        help="Resample every sample to this length. Use 0 to keep original length.",
    )

    # Backbone model configuration.
    parser.add_argument(
        "--model_arch",
        choices=["unifault", "freq_moe", "timefreq_moe"],
        default="timefreq_moe",
        help="Backbone architecture. unifault preserves the original time-domain path.",
    )
    parser.add_argument(
        "--input_domain",
        choices=["time", "fft_mag", "timefreq"],
        default="time",
        help="Input representation. freq_moe/timefreq_moe set this automatically.",
    )
    parser.add_argument(
        "--model_size",
        choices=["tiny", "small", "base"],
        default="tiny",
    )
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window_seconds", type=float, default=0.1)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--expert_overlap_ratio", type=float, default=0.25)
    parser.add_argument(
        "--expert_encoder",
        choices=["pool_mlp", "transformer"],
        default="pool_mlp",
        help="Per-band expert encoder. pool_mlp is the lightweight default.",
    )
    parser.add_argument(
        "--expert_relation",
        choices=["expert_attention", "global_attention", "graph_attention", "none"],
        default="expert_attention",
    )
    parser.add_argument(
        "--freq_pos_encoding",
        choices=["none", "linear_sincos", "log_sincos"],
        default="log_sincos",
    )
    parser.add_argument("--time_patch_seconds", type=float, default=0.005)
    parser.add_argument(
        "--time_token_conv_dim",
        type=int,
        default=0,
        help="PhysicalTimeTokenizer conv width. Use 0 to match embed_dim.",
    )
    parser.add_argument("--timefreq_transformer_layers", type=int, default=1)

    # Pretraining objective.
    parser.add_argument(
        "--pretrain_method",
        choices=["mae", "contrastive"],
        default="contrastive",
    )
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.07)

    # MAE decoder configuration.
    parser.add_argument("--decoder_embed_dim", type=int, default=128)
    parser.add_argument("--decoder_depth", type=int, default=2)
    parser.add_argument("--decoder_heads", type=int, default=4)

    # Optimization and dataloader settings.
    parser.add_argument("--pretrain_batch_size", type=int, default=512)
    parser.add_argument("--finetune_batch_size", type=int, default=64)
    parser.add_argument("--pretrain_epochs", type=int, default=5)
    parser.add_argument("--finetune_epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument(
        "--lr_scheduler",
        choices=["none", "cosine_warmup"],
        default="cosine_warmup",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Warmup ratio used by cosine warmup scheduler.",
    )
    parser.add_argument(
        "--gradient_clip_val",
        type=float,
        default=1.0,
        help="Gradient norm clipping value. Use 0 to disable.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=10,
        help="Fine-tuning early stopping patience in epochs. Use 0 to disable.",
    )

    # Data preprocessing and augmentation.
    parser.add_argument(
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
    parser.add_argument(
        "--augment_methods",
        nargs="*",
        default=[],
        choices=["jitter", "scale", "shift"],
        help="Train-split augmentations. Empty means no augmentation.",
    )
    parser.add_argument("--jitter_std", type=float, default=0.01)
    parser.add_argument("--scale_std", type=float, default=0.1)
    parser.add_argument("--shift_ratio", type=float, default=0.05)
    parser.add_argument("--augment_probability", type=float, default=0.5)

    # Checkpoint, output, and runtime settings.
    parser.add_argument("--pretrained_path", type=str, 
                        # default="log/all_small_pre_CWRU-FEMTO-HITSM_self_built-HITSM_SpectraQuest-KAIST1-KAIST2-KAIST3-MFPT-TORINO_FD-UO-XJTUSY-mixed_ft_IMS_FD_20260425_202423/finetune/best_finetune.pt"
                        default=""
                        )
    parser.add_argument("--output_dir", type=str, default="log/TPFFT")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
    )
    # Debugging shortcuts. Use 0 to disable limits.
    parser.add_argument(
        "--limit_train_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )
    parser.add_argument(
        "--limit_val_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )
    parser.add_argument(
        "--limit_test_batches",
        type=int,
        default=0,
        help="Use 0 for all batches. Useful for smoke tests.",
    )

    return parser


def parse_args():
    parser = build_parser()
    config_args, _ = parser.parse_known_args()
    config = load_yaml_config(config_args.config)
    if config:
        if "batch_size" in config:
            config.setdefault("pretrain_batch_size", config["batch_size"])
            config.setdefault("finetune_batch_size", config["batch_size"])
        valid_dests = {
            action.dest
            for action in parser._actions
            if action.dest != argparse.SUPPRESS
        }
        config = {
            key: value
            for key, value in config.items()
            if key in valid_dests
        }
        parser.set_defaults(**config)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
