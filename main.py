import argparse
import os

import torch.multiprocessing as mp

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
        # default="/data1/Unifault_release_v2/Unifault_release_v2/Unifault_release/dataset",
        help="Directory containing fine-tuning dataset folders or direct split files.",
    )
    parser.add_argument(
        "--pretrain_data_ids",
        nargs="*",
        # default=['CWRU', 'FEMTO', 'XJTUSY', 'UO', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'HITSM_SpectraQuest', 'HITSM_self_built'],
        # default=['CWRU', 'FEMTO', 'HITSM_self_built', 'HITSM_SpectraQuest', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'PU', 'TORINO_FD', 'UO', 'XJTUSY','mixed'],
        # default=['CWRU', 'FEMTO', 'HITSM_self_built', 'HITSM_SpectraQuest', 'IMS_FD', 'KAIST1', 'KAIST2', 'KAIST3', 'MFPT', 'PU', 'TORINO_FD', 'UO', 'XJTUSY'],
        # default=['CWRU_12k','CWRU_48K', 'DIRG', 'XJTU', 'Ottawa19', 'Ottawa23', 'JNU','FEMTO','SEU','HUST24'],
        # default=['CWRU_12k','CWRU_48k', 'DIRG', 'XJTU','SEU', 'HUST24', 'FEMTO'],
        # default  = ['CWRU_12k','CWRU_48k', 'DIRG', 'XJTU', 'Ottawa19', 'Ottawa23','FEMTO','HUST24', 'HUST_gear', 'MFPT_sr48828', 'MFPT_sr97656', 'HIT23'],
        default  = ['CWRU_12k','CWRU_48k', 'DIRG', 'FEMTO'],
        help="Dataset folders under pretrain_data_dir. Empty means auto-detect all.",
    )
    parser.add_argument(
        "--finetune_data_ids",
        nargs="*",
        # default=['PU','JNU', 'SEU_Bearing', 'SEU_Gear', 'SDUST_Bearing_2channel', 'SDUST_Gear_2channel', 'WT'],
        default= ['PU','JNU', 'SEU_Bearing', 'SEU_Gear'],
        help="Dataset folders under finetune_data_dir. Empty means auto-detect all.",
    )
    # Backbone model configuration.
    parser.add_argument(
        "--model_arch",
        choices=["unifault", "time_only", "freq_only", "timefreq", "stft_vit", "TF-ProFM"],
        default="timefreq",
        help=(
            "Backbone architecture: unifault, time_only, freq_only, "
            "timefreq, stft_vit, or TF-ProFM."
        ),
    )
    parser.add_argument(
        "--model_size",
        choices=["tiny", "small", "base"],
        default="tiny",
        help="Preset for embed_dim/heads/depth/default contrastive projection size.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout used by Transformer encoders, classifiers, and MAE decoders.",
    )
    parser.add_argument(
        "--window_seconds",
        type=float,
        default=0.1,
        help=(
            "Physical duration in seconds represented by each sample. Used by "
            "time_only/timefreq frequency coordinates and stft_vit sample-rate inference."
        ),
    )

    # UniFault-only model configuration.
    parser.add_argument(
        "--unifault_resample_len",
        type=int,
        default=1024,
        help="UniFault only: resample each input sample to this length before patching.",
    )
    parser.add_argument(
        "--unifault_patch_size",
        type=int,
        default=64,
        help=(
            "UniFault only: number of resampled time points in each non-overlapping "
            "UniFault patch."
        ),
    )

    # TF-ProFM baseline configuration.
    parser.add_argument("--tf_profm_input_len", type=int, default=1024)
    parser.add_argument("--tf_profm_patch_len", type=int, default=256)
    parser.add_argument("--tf_profm_num_patches", type=int, default=16)
    parser.add_argument("--tf_profm_d_model", type=int, default=256)
    parser.add_argument("--tf_profm_d_ffn", type=int, default=512)
    parser.add_argument("--tf_profm_layers", type=int, default=6)
    parser.add_argument("--tf_profm_heads", type=int, default=4)
    parser.add_argument("--tf_profm_feature_dim", type=int, default=4096)
    parser.add_argument("--tf_profm_instance_dim", type=int, default=128)
    parser.add_argument("--tf_profm_cluster_dim", type=int, default=32)
    parser.add_argument("--tf_profm_head_hidden", type=int, default=256)
    parser.add_argument("--tf_profm_temperature", type=float, default=0.1)
    parser.add_argument("--tf_profm_time_shift", type=int, default=512)
    parser.add_argument("--tf_profm_noise_std", type=float, default=0.1)

    # Contrastive pretraining configuration.
    parser.add_argument(
        "--contrastive_projection_dim",
        type=int,
        default=0,
        help=(
            "Contrastive only: output dimension of projection heads. "
            "Use 0 for the model-size default."
        ),
    )
    parser.add_argument(
        "--contrastive_temperature",
        type=float,
        default=0.07,
        help="Contrastive only: NT-Xent temperature.",
    )
    parser.add_argument(
        "--contrastive_diff_sr_negatives",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Contrastive only: when enabled, only samples with different inferred "
            "sample rates are used as batch negatives. The positive pair remains "
            "each sample's two views."
        ),
    )

    # Time-branch configuration, used by time_only and timefreq.
    parser.add_argument(
        "--time_patch_seconds",
        type=float,
        default=0.005,
        help=(
            "time_only/timefreq: physical duration of each time-domain token "
            "before patch-internal aggregation."
        ),
    )
    parser.add_argument(
        "--time_patch_aggregation",
        choices=["rbf", "attention"],
        default="attention",
        help=(
            "time_only/timefreq: aggregation method inside each physical time "
            "patch. rbf keeps continuous kernel aggregation; attention uses a "
            "masked learnable-query attention over points in the patch."
        ),
    )
    parser.add_argument(
        "--time_transformer_layers",
        type=int,
        default=4,
        help="time_only/timefreq: number of Transformer layers in the time branch.",
    )
    # Frequency-branch configuration, used by freq_only and timefreq.
    parser.add_argument(
        "--freq_tokenizer",
        choices=["global_fft", "patch_fft"],
        default="global_fft",
        help=(
            "freq_only/timefreq: frequency tokenizer mode. global_fft keeps the "
            "existing one-global-FFT-bin-per-token path; patch_fft builds "
            "frequency patch tokens from physical-time local FFTs."
        ),
    )
    parser.add_argument(
        "--freq_max_bins",
        type=int,
        default=600,
        help=(
            "freq_only/timefreq: keep the first N non-DC FFT bins. "
            "Use 0 to keep all non-DC bins in each batch."
        ),
    )
    parser.add_argument(
        "--freq_transformer_layers",
        type=int,
        default=4,
        help="freq_only/timefreq: number of Transformer layers in the frequency branch.",
    )
    parser.add_argument(
        "--freq_bin_dropout",
        type=float,
        default=0.05,
        help=(
            "freq_only/stft_vit contrastive augmentation: probability of dropping "
            "frequency bins."
        ),
    )
    parser.add_argument(
        "--fft_device",
        choices=["cpu", "gpu"],
        default="cpu",
        help=(
            "Where to compute FFT magnitude for freq_only/timefreq inputs. "
            "cpu keeps the existing DataLoader transform path; gpu computes "
            "batched FFT after moving each batch to the training device."
        ),
    )
    parser.add_argument(
        "--patch_fft_window",
        choices=["rect", "hann"],
        default="rect",
        help="patch_fft only: window applied before each local rFFT.",
    )
    parser.add_argument(
        "--patch_fft_log_magnitude",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="patch_fft only: apply log1p to each local FFT magnitude.",
    )
    parser.add_argument(
        "--patch_fft_num_queries",
        type=int,
        default=1,
        help=(
            "patch_fft only: number of learnable query tokens used to aggregate "
            "local frequency-bin tokens inside each time patch."
        ),
    )

    # STFT-ViT-only configuration.
    parser.add_argument(
        "--stft_window_seconds",
        type=float,
        default=0.01,
        help="stft_vit only: physical STFT window duration in seconds.",
    )
    parser.add_argument(
        "--stft_stride_seconds",
        type=float,
        default=0.005,
        help="stft_vit only: physical STFT hop/stride duration in seconds.",
    )
    parser.add_argument(
        "--stft_band_edges_hz",
        type=str,
        default="0,1000,2000,4000,8000,12000",
        help=(
            "stft_vit only: comma-separated fixed frequency band edges in Hz. "
            "Bins above the last edge are discarded."
        ),
    )
    parser.add_argument(
        "--stft_patch_freq_bins",
        type=int,
        default=4,
        help="stft_vit only: number of STFT frequency bins per ViT patch.",
    )
    parser.add_argument(
        "--stft_patch_time_frames",
        type=int,
        default=2,
        help="stft_vit only: number of STFT time frames per ViT patch.",
    )
    parser.add_argument(
        "--stft_cls_tokens",
        type=int,
        default=1,
        help="stft_vit only: number of learnable CLS tokens per frequency band.",
    )
    parser.add_argument(
        "--stft_transformer_layers",
        type=int,
        default=4,
        help="stft_vit only: number of Transformer layers in each band encoder.",
    )

    # Pretraining objective.
    parser.add_argument(
        "--pretrain_method",
        choices=["mae", "contrastive", "contrastcluster"],
        default="contrastive",
        help=(
            "Pretraining objective. MAE supports unifault/time_only/freq_only/stft_vit; "
            "timefreq supports contrastive only; TF-ProFM supports contrastcluster."
        ),
    )
    parser.add_argument(
        "--mae_mask_ratio",
        type=float,
        default=0.5,
        help="MAE only: fraction of valid tokens/patches to mask.",
    )

    # MAE decoder configuration.
    parser.add_argument(
        "--mae_decoder_embed_dim",
        type=int,
        default=128,
        help="MAE only: decoder embedding dimension.",
    )
    parser.add_argument(
        "--mae_decoder_depth",
        type=int,
        default=2,
        help="MAE only: number of decoder Transformer layers.",
    )
    parser.add_argument(
        "--mae_decoder_heads",
        type=int,
        default=4,
        help="MAE only: number of decoder attention heads.",
    )

    # Optimization and dataloader settings.
    parser.add_argument("--pretrain_batch_size", type=int, default=256)
    parser.add_argument("--finetune_batch_size", type=int, default=64)
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=512,
        help=(
            "Batch size for fine-tuning val/test. Use 0 to reuse "
            "finetune_batch_size."
        ),
    )
    parser.add_argument(
        "--finetune_task",
        choices=["classification", "anomaly_detection"],
        default="classification",
        help=(
            "Fine-tuning task. classification keeps supervised CE training; "
            "anomaly_detection fits a frozen-feature anomaly detector using "
            "train samples whose label equals ad_normal_label."
        ),
    )
    parser.add_argument(
        "--ad_scorer",
        choices=["mahalanobis", "knn", "svdd"],
        default="svdd",
        help=(
            "anomaly_detection only: scoring head on features. "
            "mahalanobis fits one Gaussian normal model; knn uses distance to "
            "nearest train-normal features; svdd fine-tunes the encoder with "
            "normal-only center loss."
        ),
    )
    parser.add_argument(
        "--ad_knn_k",
        type=int,
        default=1,
        help="anomaly_detection only: number of nearest normal features for KNN scoring.",
    )
    parser.add_argument(
        "--ad_normal_label",
        type=int,
        default=0,
        help="anomaly_detection only: label treated as normal during fitting.",
    )
    parser.add_argument(
        "--ad_threshold",
        choices=["best_f1", "quantile"],
        default="best_f1",
        help=(
            "anomaly_detection only: choose decision threshold from validation "
            "best-F1 or train-normal score quantile."
        ),
    )
    parser.add_argument(
        "--ad_quantile",
        type=float,
        default=0.99,
        help="anomaly_detection only: train-normal score quantile for threshold.",
    )
    parser.add_argument(
        "--ad_covariance_reg",
        type=float,
        default=1e-4,
        help="anomaly_detection only: diagonal regularization for covariance inverse.",
    )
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
    parser.add_argument(
        "--augment_jitter_std",
        type=float,
        default=0.01,
        help="Train augmentation and single-modal contrastive views: Gaussian noise std.",
    )
    parser.add_argument(
        "--augment_scale_std",
        type=float,
        default=0.1,
        help="Train augmentation and contrastive views: multiplicative scale std.",
    )
    parser.add_argument(
        "--augment_shift_ratio",
        type=float,
        default=0.05,
        help="Train augmentation and time_only contrastive views: max time shift ratio.",
    )
    parser.add_argument(
        "--augment_probability",
        type=float,
        default=0.5,
        help="Probability for each selected train-split data augmentation.",
    )

    # Checkpoint, output, and runtime settings.
    parser.add_argument("--pretrained_path", type=str, 
                        # default="log/TPFFT/unifault/all_unifault_tiny_len1024_pre_CWRU-FEMTO-XJTUSY-UO-IMS_FD-KAIST1-KAIST2-KAIST3-MFPT-HITSM_SpectraQuest-HITSM_self_built_ft_PU_20260505_204207/pretrain/best_pretrain.pt"
                        default=""
                        )
    parser.add_argument(
        "--pretrained_run",
        type=str,
        default="",
        help=(
            "Run name under output_dir/model_arch used to resolve a pretraining "
            "checkpoint without passing the full path."
        ),
    )
    parser.add_argument(
        "--pretrained_checkpoint",
        type=str,
        default="best",
        help=(
            "Checkpoint selector for --pretrained_run: best, latest, or epoch:N."
        ),
    )
    parser.add_argument("--output_dir", type=str, default="log/TPFFT")
    parser.add_argument(
        "--save_logs",
        "--save-logs",
        dest="save_logs",
        action="store_true",
        default=True,
        help="Save all run artifacts, including text logs, summaries, results, and checkpoints.",
    )
    parser.add_argument(
        "--no_save_logs",
        "--no-save-logs",
        dest="save_logs",
        action="store_false",
        help="Disable all run artifact saving, including checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--devices",
        type=str,
        default="",
        help=(
            "Comma-separated CUDA device ids. Use one id for single GPU, "
            "or multiple ids to launch single-node DDP, e.g. 0,1."
        ),
    )
    parser.add_argument("--master_addr", type=str, default="127.0.0.1")
    parser.add_argument("--master_port", type=int, default=29500)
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


def _parse_devices(devices):
    if not devices:
        return []
    return [device.strip() for device in devices.split(",") if device.strip()]


def _ddp_worker(local_rank, args):
    world_size = len(args._device_ids)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_ADDR", args.master_addr)
    os.environ.setdefault("MASTER_PORT", str(args.master_port))
    run(args)


def launch_or_run(args):
    device_ids = _parse_devices(args.devices)

    if "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        run(args)
        return

    if len(device_ids) == 0:
        run(args)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device_ids)
    if len(device_ids) == 1:
        args.device = "cuda:0"
        run(args)
        return

    args._device_ids = device_ids
    mp.spawn(
        _ddp_worker,
        args=(args,),
        nprocs=len(device_ids),
        join=True,
    )


if __name__ == "__main__":
    launch_or_run(parse_args())
