import datetime
import functools
import hashlib
import os

import numpy as np

from cli_args.fisher import fisher_size_config
from cli_args.fisher import resolve_fisher_hf_model
from cli_args.moment_baseline import resolve_moment_hf_model
from cli_args.gpt4ts import gpt4ts_patch_count
from trainer.fine_tuning_trainer import train_finetuning
from trainer.pretraining_trainer import train_pretraining
from utils.config import save_args_yaml
from utils.data_loader import DummyTarget
from utils.data_loader import SUPPORTED_SPLIT_EXTENSIONS
from utils.data_loader import build_file_dataloader
from utils.data_loader import compute_dataset_stats
from utils.data_loader import build_transform
from utils.data_loader import dataset_entries
from utils.data_loader import pad_frequency_collate
from utils.data_loader import pad_stft_collate
from utils.data_loader import pad_time_collate
from utils.data_loader import pad_timefreq_collate
from utils.data_loader import infer_num_classes_from_file
from utils.data_loader import inspect_data_file
from utils.data_loader import load_class_labels
from utils.distributed import barrier
from utils.distributed import broadcast_object
from utils.distributed import cleanup_distributed
from utils.distributed import get_world_size
from utils.distributed import init_distributed
from utils.distributed import is_main_process
from utils.distributed import per_rank_batch_size
from utils.distributed import select_device
from utils.precision import precision_summary
from utils.run_logging import safe_tag
from utils.run_logging import write_run_info
from utils.seed import set_seed


MODEL_CONFIGS = {
    "tiny": {
        "embed_dim": 128,
        "heads": 4,
        "depth": 4,
        "contrastive_projection_dim": 16,
    },
    "small": {
        "embed_dim": 256,
        "heads": 8,
        "depth": 8,
        "contrastive_projection_dim": 32,
    },
    "base": {
        "embed_dim": 512,
        "heads": 12,
        "depth": 16,
        "contrastive_projection_dim": 16,
    },
}

SPLIT_NAMES = ("train", "val", "test")


def _positive_int_csv(value, name):
    try:
        values = [
            int(item.strip())
            for item in str(value).split(",")
            if item.strip()
        ]
    except ValueError as exc:
        raise ValueError("%s must contain comma-separated integers" % name) from exc
    if not values or any(item <= 0 for item in values):
        raise ValueError("%s must contain positive integers" % name)
    return values


def apply_model_config(args):
    if args.model_arch == "GPT4TS":
        args.embed_dim = 768
        args.heads = 12
        args.depth = int(args.gpt4ts_layers)
        if int(getattr(args, "contrastive_projection_dim", 0)) <= 0:
            args.contrastive_projection_dim = 16
        return

    if args.model_arch == "FISHER":
        fisher_size = getattr(args, "fisher_size", "tiny")
        args.fisher_hf_model = resolve_fisher_hf_model(
            fisher_size,
            getattr(args, "fisher_hf_model", ""),
        )
        for key, value in fisher_size_config(fisher_size).items():
            setattr(args, key, value)
        if int(getattr(args, "contrastive_projection_dim", 0)) <= 0:
            args.contrastive_projection_dim = 16
        return

    if args.model_arch == "MOMENT":
        moment_configs = {
            "small": {"embed_dim": 512, "heads": 6, "depth": 8},
            "base": {"embed_dim": 768, "heads": 12, "depth": 12},
        }
        if args.model_size not in moment_configs:
            raise ValueError("MOMENT model_size must be small or base")
        for key, value in moment_configs[args.model_size].items():
            setattr(args, key, value)
        if int(getattr(args, "contrastive_projection_dim", 0)) <= 0:
            args.contrastive_projection_dim = 16
        return

    if args.model_arch == "timefreq":
        time_frequency_embed_dim = int(getattr(args, "time_frequency_embed_dim", 0))
        time_frequency_heads = int(getattr(args, "time_frequency_heads", 0))
        contrastive_projection_dim = int(
            getattr(args, "contrastive_projection_dim", 0)
        )
        if time_frequency_embed_dim <= 0:
            raise ValueError(
                "timefreq requires explicit time_frequency_embed_dim > 0"
            )
        if time_frequency_heads <= 0:
            raise ValueError("timefreq requires explicit time_frequency_heads > 0")
        if contrastive_projection_dim <= 0:
            raise ValueError(
                "timefreq requires explicit contrastive_projection_dim > 0"
            )
        args.embed_dim = time_frequency_embed_dim
        args.heads = time_frequency_heads
        args.depth = max(
            int(getattr(args, "time_transformer_layers", 1)),
            int(getattr(args, "freq_transformer_layers", 1)),
        )
        return

    config = MODEL_CONFIGS[args.model_size]
    for key, value in config.items():
        if key == "contrastive_projection_dim" and int(getattr(args, key, 0)) > 0:
            continue
        setattr(args, key, value)

    if args.model_arch in ["time_only", "freq_only", "timefreq"]:
        time_frequency_embed_dim = int(getattr(args, "time_frequency_embed_dim", 0))
        time_frequency_heads = int(getattr(args, "time_frequency_heads", 0))
        if time_frequency_embed_dim > 0:
            args.embed_dim = time_frequency_embed_dim
        if time_frequency_heads > 0:
            args.heads = time_frequency_heads


def configure_model_arch(args):
    input_length_mode = str(
        getattr(args, "input_length_mode", "auto")
    )
    input_target_len = int(getattr(args, "input_target_len", 0))
    if input_target_len < 0:
        raise ValueError("input_target_len must be >= 0")
    if (
        input_length_mode in ["resample", "truncate"]
        and input_target_len <= 0
    ):
        raise ValueError(
            "input_target_len must be > 0 when input_length_mode=%s"
            % input_length_mode
        )
    if args.pretrain_method == "contrastive" and args.contrastive_projection_dim <= 0:
        raise ValueError("contrastive_projection_dim must be > 0 for contrastive pretraining")
    if float(getattr(args, "time_self_contrast_weight", 0.0)) < 0:
        raise ValueError("time_self_contrast_weight must be >= 0")
    if float(getattr(args, "freq_self_contrast_weight", 0.0)) < 0:
        raise ValueError("freq_self_contrast_weight must be >= 0")
    if args.pretrain_method == "contrastcluster" and args.model_arch != "TF-ProFM":
        raise ValueError("contrastcluster pretraining is only supported for TF-ProFM")
    if args.pretrain_method == "time_fft_recon":
        if args.model_arch != "time_only":
            raise ValueError("time_fft_recon pretraining is only supported for time_only")
        if int(getattr(args, "time_fft_recon_bins", 0)) < 0:
            raise ValueError("time_fft_recon_bins must be >= 0")
    freq_tokenizer = getattr(args, "freq_tokenizer", "global_fft")
    model_fft_tokenizers = ["patch_fft", "fft_patch_conv"]
    if freq_tokenizer not in ["global_fft"] + model_fft_tokenizers:
        raise ValueError("freq_tokenizer must be global_fft, patch_fft, or fft_patch_conv")
    if int(getattr(args, "freq_max_bins", 0)) < 0:
        raise ValueError("freq_max_bins must be >= 0")
    if freq_tokenizer in model_fft_tokenizers:
        if args.model_arch not in ["freq_only", "timefreq"]:
            raise ValueError("%s freq_tokenizer is only supported for freq_only/timefreq" % freq_tokenizer)
        if args.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for %s" % freq_tokenizer)
    if freq_tokenizer == "patch_fft":
        if args.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0 for patch_fft")
        if getattr(args, "patch_fft_window", "rect") not in ["rect", "hann"]:
            raise ValueError("patch_fft_window must be rect or hann")
        if int(getattr(args, "patch_fft_num_queries", 1)) <= 0:
            raise ValueError("patch_fft_num_queries must be > 0")
        if (
            args.model_arch == "freq_only" and
            getattr(args, "stage", "all") in ["pretrain", "all"] and
            args.pretrain_method == "mae"
        ):
            raise ValueError(
                "freq_only patch_fft does not support MAE pretraining; "
                "use --pretrain_method contrastive or --freq_tokenizer global_fft."
            )
    if freq_tokenizer == "fft_patch_conv":
        if int(getattr(args, "freq_patch_size", 0)) <= 0:
            raise ValueError("freq_patch_size must be > 0 for fft_patch_conv")
    if (
        freq_tokenizer == "global_fft"
        and getattr(args, "freq_position_encoding", "additive_log_sincos")
        == "harmonic_pope"
    ):
        if float(getattr(args, "freq_pope_sigma", 0.08)) <= 0:
            raise ValueError("freq_pope_sigma must be > 0")
        if float(getattr(args, "freq_rope_base", 10000.0)) <= 1:
            raise ValueError("freq_rope_base must be > 1")
    if args.model_arch == "time_only":
        args.input_domain = "time_masked"
        if args.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0 for %s" % args.model_arch)
        if args.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for %s" % args.model_arch)
    elif args.model_arch == "freq_only":
        args.input_domain = "time_masked" if freq_tokenizer in model_fft_tokenizers else "fft_mag"
        if args.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for %s" % args.model_arch)
    elif args.model_arch == "timefreq":
        args.input_domain = "time_masked" if freq_tokenizer in model_fft_tokenizers else "timefreq"
        fusion_mode = str(getattr(args, "timefreq_fusion", "concat"))
        if fusion_mode not in ["concat", "learned_gate"]:
            raise ValueError(
                "timefreq_fusion must be concat or learned_gate"
            )
        if (
            fusion_mode == "learned_gate"
            and getattr(args, "finetune_method", "train") == "knn"
        ):
            raise ValueError(
                "timefreq_fusion=learned_gate requires "
                "finetune_method=train because the fusion gate is learned "
                "from target labels"
            )
        if args.pretrain_method == "mae":
            raise ValueError(
                "timefreq uses cross-modal contrastive pretraining; "
                "use time_only/freq_only for MAE ablations."
            )
        if args.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0 for %s" % args.model_arch)
        if args.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for %s" % args.model_arch)
    elif args.model_arch == "stft_vit":
        args.input_domain = "stft"
        if args.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for %s" % args.model_arch)
        if args.stft_window_seconds <= 0:
            raise ValueError("stft_window_seconds must be > 0 for %s" % args.model_arch)
        if args.stft_stride_seconds <= 0:
            raise ValueError("stft_stride_seconds must be > 0 for %s" % args.model_arch)
        if args.stft_patch_freq_bins <= 0:
            raise ValueError("stft_patch_freq_bins must be > 0 for %s" % args.model_arch)
        if args.stft_patch_time_frames <= 0:
            raise ValueError("stft_patch_time_frames must be > 0 for %s" % args.model_arch)
        if args.stft_cls_tokens <= 0:
            raise ValueError("stft_cls_tokens must be > 0 for %s" % args.model_arch)
    elif args.model_arch == "unifault":
        args.input_domain = "time"
    elif args.model_arch == "TF-ProFM":
        args.input_domain = "time"
        if args.pretrain_method not in ["contrastcluster"]:
            raise ValueError("TF-ProFM requires --pretrain_method contrastcluster")
        if args.tf_profm_input_len <= 0:
            raise ValueError("tf_profm_input_len must be > 0 for TF-ProFM")
        if args.tf_profm_patch_len <= 0:
            raise ValueError("tf_profm_patch_len must be > 0 for TF-ProFM")
        if args.tf_profm_num_patches <= 0:
            raise ValueError("tf_profm_num_patches must be > 0 for TF-ProFM")
        if args.tf_profm_patch_len > args.tf_profm_input_len:
            raise ValueError("tf_profm_patch_len cannot exceed tf_profm_input_len")
        if args.tf_profm_d_model % args.tf_profm_heads != 0:
            raise ValueError("tf_profm_d_model must be divisible by tf_profm_heads")
    elif args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        cnn_representation = str(args.cnn_baseline_input_representation)
        if cnn_representation == "time":
            args.input_domain = "time"
        elif cnn_representation == "global_fft":
            args.input_domain = "fft_mag"
        elif cnn_representation == "patch_fft":
            args.input_domain = "patch_fft_mag"
        else:
            raise ValueError(
                "Unsupported cnn_baseline_input_representation: %s"
                % cnn_representation
            )
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "%s is a supervised baseline and supports stage=finetune only"
                % args.model_arch
            )
        if int(args.cnn_baseline_input_len) <= 0:
            raise ValueError("cnn_baseline_input_len must be > 0")
        if int(args.cnn_baseline_embedding_dim) <= 0:
            raise ValueError("cnn_baseline_embedding_dim must be > 0")
        if int(args.cnn_baseline_pool_bins) < 0:
            raise ValueError("cnn_baseline_pool_bins must be >= 0")
        if int(args.cnn_patch_fft_bins_per_patch) <= 0:
            raise ValueError("cnn_patch_fft_bins_per_patch must be > 0")
        if cnn_representation == "global_fft" and int(args.freq_max_bins) <= 0:
            raise ValueError("CNN global_fft requires freq_max_bins > 0")
        if cnn_representation == "patch_fft":
            if float(args.window_seconds) <= 0:
                raise ValueError("CNN patch_fft requires window_seconds > 0")
            if float(args.time_patch_seconds) <= 0:
                raise ValueError("CNN patch_fft requires time_patch_seconds > 0")
    elif args.model_arch == "SimpleTransformer":
        representation = str(args.cnn_baseline_input_representation)
        if representation == "time":
            args.input_domain = "time"
        elif representation == "global_fft":
            args.input_domain = "fft_mag"
        elif representation == "patch_fft":
            args.input_domain = "patch_fft_mag"
        elif representation == "stft":
            args.input_domain = "stft"
        else:
            raise ValueError(
                "Unsupported cnn_baseline_input_representation: %s"
                % representation
            )
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "SimpleTransformer supports stage=finetune only"
            )
        positive_fields = [
            "cnn_baseline_input_len",
            "simple_transformer_patch_size",
            "simple_transformer_d_model",
            "simple_transformer_heads",
            "simple_transformer_layers",
            "simple_transformer_ffn_multiplier",
            "stft_patch_freq_bins",
            "stft_patch_time_frames",
        ]
        for field in positive_fields:
            if int(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
        if (
            int(args.simple_transformer_d_model)
            % int(args.simple_transformer_heads)
            != 0
        ):
            raise ValueError(
                "simple_transformer_d_model must be divisible by "
                "simple_transformer_heads"
            )
        if int(args.cnn_patch_fft_bins_per_patch) <= 0:
            raise ValueError("cnn_patch_fft_bins_per_patch must be > 0")
        if representation == "global_fft" and int(args.freq_max_bins) <= 0:
            raise ValueError(
                "SimpleTransformer global_fft requires freq_max_bins > 0"
            )
        if representation == "patch_fft":
            if float(args.window_seconds) <= 0:
                raise ValueError(
                    "SimpleTransformer patch_fft requires window_seconds > 0"
                )
            if float(args.time_patch_seconds) <= 0:
                raise ValueError(
                    "SimpleTransformer patch_fft requires "
                    "time_patch_seconds > 0"
                )
        if representation == "stft":
            if float(args.window_seconds) <= 0:
                raise ValueError(
                    "SimpleTransformer STFT requires window_seconds > 0"
                )
            if float(args.stft_window_seconds) <= 0:
                raise ValueError(
                    "SimpleTransformer STFT requires "
                    "stft_window_seconds > 0"
                )
            if float(args.stft_stride_seconds) <= 0:
                raise ValueError(
                    "SimpleTransformer STFT requires "
                    "stft_stride_seconds > 0"
                )
    elif args.model_arch == "LSTM":
        args.input_domain = "time"
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "LSTM is a supervised baseline and supports stage=finetune only"
            )
        positive_fields = [
            "lstm_input_len",
            "lstm_patch_len",
            "lstm_num_patches",
            "lstm_d_model",
            "lstm_layers",
            "lstm_feature_dim",
            "lstm_head_hidden",
        ]
        for field in positive_fields:
            if int(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
    elif args.model_arch == "MOMENT":
        args.input_domain = "time"
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "MOMENT loads a Hugging Face pretrained checkpoint and "
                "supports framework stage=finetune only"
            )
        if int(args.moment_input_len) != 512:
            raise ValueError(
                "Official MOMENT checkpoints require moment_input_len=512"
            )
        args.moment_hf_model = resolve_moment_hf_model(
            args.model_size,
            args.moment_hf_model,
        )
    elif args.model_arch == "GPT4TS":
        args.input_domain = "time"
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "GPT4TS uses pretrained GPT-2 and supports "
                "framework stage=finetune only"
            )
        if int(args.gpt4ts_patch_size) <= 0:
            raise ValueError("gpt4ts_patch_size must be > 0")
        if int(args.gpt4ts_stride) <= 0:
            raise ValueError("gpt4ts_stride must be > 0")
        if not 1 <= int(args.gpt4ts_layers) <= 12:
            raise ValueError("gpt4ts_layers must be in [1, 12] for GPT-2")
        if not str(args.gpt4ts_hf_model).strip():
            raise ValueError("gpt4ts_hf_model must not be empty")
    elif args.model_arch == "C-Transformer":
        args.input_domain = "time"
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "C-Transformer is a supervised baseline and supports "
                "stage=finetune only"
            )
        positive_fields = [
            "c_transformer_input_len",
            "c_transformer_d_model",
            "c_transformer_heads",
            "c_transformer_layers",
            "c_transformer_ffn_multiplier",
        ]
        for field in positive_fields:
            if int(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
        if args.c_transformer_d_model % args.c_transformer_heads != 0:
            raise ValueError(
                "c_transformer_d_model must be divisible by "
                "c_transformer_heads"
            )
        channels = _positive_int_csv(
            args.c_transformer_cnn_channels,
            "c_transformer_cnn_channels",
        )
        kernels = _positive_int_csv(
            args.c_transformer_kernel_sizes,
            "c_transformer_kernel_sizes",
        )
        strides = _positive_int_csv(
            args.c_transformer_strides,
            "c_transformer_strides",
        )
        if not (len(channels) == len(kernels) == len(strides)):
            raise ValueError(
                "C-Transformer CNN channels, kernel sizes, and strides must "
                "have the same number of entries"
            )
    elif args.model_arch == "HSE":
        args.input_domain = "time_masked"
        if getattr(args, "stage", "all") not in [
            "pretrain",
            "finetune",
            "all",
        ]:
            raise ValueError(
                "HSE stage must be pretrain, finetune, or all"
            )
        if (
            getattr(args, "stage", "all") in ["pretrain", "all"]
            and args.pretrain_method != "contrastive"
        ):
            raise ValueError("HSE pretraining requires pretrain_method=contrastive")
        positive_fields = [
            "hse_patch_size_l",
            "hse_patch_size_c",
            "hse_num_patches",
        ]
        for field in positive_fields:
            if int(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
        if float(args.window_seconds) <= 0:
            raise ValueError("window_seconds must be > 0 for HSE")
    elif args.model_arch == "FISHER":
        args.input_domain = "time_masked"
        if getattr(args, "stage", "finetune") != "finetune":
            raise ValueError(
                "Official FISHER loads pretrained checkpoints and supports "
                "framework stage=finetune only"
            )
        if float(args.window_seconds) <= 0:
            raise ValueError("window_seconds must be > 0 for FISHER")
        positive_fields = [
            "fisher_stft_window_seconds",
            "fisher_stft_hop_seconds",
            "fisher_max_time_frames",
            "fisher_spec_std",
        ]
        for field in positive_fields:
            if float(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
        args.fisher_hf_model = resolve_fisher_hf_model(
            getattr(args, "fisher_size", "tiny"),
            getattr(args, "fisher_hf_model", ""),
        )
    elif args.model_arch == "short_window_adapted_fisher":
        args.input_domain = "time_masked"
        if getattr(args, "stage", "all") not in [
            "pretrain",
            "finetune",
            "all",
        ]:
            raise ValueError(
                "ShortWindowAdaptedFISHER stage must be pretrain, "
                "finetune, or all"
            )
        if (
            getattr(args, "stage", "all") in ["pretrain", "all"]
            and args.pretrain_method != "mae"
        ):
            raise ValueError(
                "ShortWindowAdaptedFISHER pretraining requires "
                "pretrain_method=mae"
            )
        positive_fields = [
            "fisher_stft_window_seconds",
            "fisher_stft_hop_seconds",
            "fisher_freq_max_bins",
            "fisher_target_time_frames",
            "fisher_patch_freq_size",
            "fisher_patch_time_size",
            "fisher_embed_dim",
            "fisher_depth",
            "fisher_heads",
            "fisher_mlp_ratio",
        ]
        for field in positive_fields:
            if float(getattr(args, field)) <= 0:
                raise ValueError("%s must be > 0" % field)
        if (
            int(args.fisher_target_time_frames)
            % int(args.fisher_patch_time_size)
            != 0
        ):
            raise ValueError(
                "fisher_patch_time_size must divide "
                "fisher_target_time_frames"
            )
        if (
            int(args.fisher_freq_max_bins)
            < int(args.fisher_patch_freq_size)
        ):
            raise ValueError(
                "fisher_freq_max_bins must be at least "
                "fisher_patch_freq_size"
            )
        if int(args.fisher_embed_dim) % int(args.fisher_heads) != 0:
            raise ValueError(
                "fisher_embed_dim must be divisible by fisher_heads"
            )
        if float(args.window_seconds) <= 0:
            raise ValueError(
                "window_seconds must be > 0 for "
                "ShortWindowAdaptedFISHER"
            )
    else:
        raise ValueError("Unsupported model_arch: %s" % args.model_arch)


def _resample_target_len(args):
    input_length_mode = str(
        getattr(args, "input_length_mode", "auto")
    )
    if input_length_mode == "preserve":
        return 0
    if input_length_mode in ["resample", "truncate"]:
        return int(args.input_target_len)
    if args.model_arch == "TF-ProFM":
        return int(args.tf_profm_input_len)
    if args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        return int(args.cnn_baseline_input_len)
    if args.model_arch == "SimpleTransformer":
        return int(args.cnn_baseline_input_len)
    if args.model_arch == "LSTM":
        return int(args.lstm_input_len)
    if args.model_arch == "MOMENT":
        return int(args.moment_input_len)
    if args.model_arch == "GPT4TS":
        return 0
    if args.model_arch == "C-Transformer":
        return int(args.c_transformer_input_len)
    if args.model_arch == "HSE":
        return 0
    if args.model_arch == "FISHER":
        return 0
    if args.model_arch == "short_window_adapted_fisher":
        return 0
    return int(args.unifault_resample_len)


def _time_length_mode(args):
    input_length_mode = str(
        getattr(args, "input_length_mode", "auto")
    )
    if input_length_mode != "auto":
        return input_length_mode
    if args.model_arch == "MOMENT":
        return "resample"
    if args.model_arch == "GPT4TS":
        return "preserve"
    if args.model_arch in [
        "TF-ProFM",
        "WDCNN",
        "QCNN",
        "SimpleCNN",
        "SimpleTransformer",
        "LSTM",
        "C-Transformer",
    ]:
        return "resample_short_truncate_long"
    if args.model_arch == "unifault":
        return "resample"
    return "preserve"


def _split_stems(split, require_targets=False, finetune_shot=0):
    if split != "train" or not require_targets:
        return [split]
    finetune_shot = int(finetune_shot)
    if finetune_shot < 0:
        raise ValueError("finetune_shot must be >= 0")
    if finetune_shot > 0:
        return ["train_%dshot" % finetune_shot]
    return ["train_1p", "train"]


def _find_split_path(dataset_dir, split, require_targets=False, finetune_shot=0):
    for stem in _split_stems(
        split,
        require_targets=require_targets,
        finetune_shot=finetune_shot,
    ):
        candidates = []
        for extension in SUPPORTED_SPLIT_EXTENSIONS:
            split_path = os.path.join(dataset_dir, "%s%s" % (stem, extension))
            if os.path.isfile(split_path):
                candidates.append(split_path)

        if len(candidates) > 1:
            raise ValueError(
                "Multiple split files found for %s (%s) in %s: %s"
                % (split, stem, dataset_dir, candidates)
            )
        if len(candidates) == 1:
            return candidates[0]
    return ""


def _data_dir_has_splits(data_dir):
    return any(
        _find_split_path(data_dir, split, require_targets=False) or
        _find_split_path(data_dir, split, require_targets=True)
        for split in SPLIT_NAMES
    )


def _discover_data_ids(data_dir):
    if not os.path.isdir(data_dir):
        raise IOError("Data directory not found: %s" % data_dir)

    if _data_dir_has_splits(data_dir):
        return ["."]

    data_ids = []
    for name in sorted(os.listdir(data_dir)):
        dataset_dir = os.path.join(data_dir, name)
        if os.path.isdir(dataset_dir) and _data_dir_has_splits(dataset_dir):
            data_ids.append(name)

    if len(data_ids) == 0:
        raise IOError(
            "No dataset folders with h5/parquet splits found in: %s" % data_dir
        )
    return data_ids


def _resolve_data_ids(data_dir, requested_data_ids):
    if requested_data_ids:
        return list(requested_data_ids)
    return _discover_data_ids(data_dir)


def _dataset_dir(data_dir, data_id):
    if data_id == ".":
        return data_dir
    if os.path.isabs(data_id):
        return data_id
    return os.path.join(data_dir, data_id)


def _is_valid_split(data_path, require_targets):
    try:
        metadata = inspect_data_file(data_path, require_targets=require_targets)
        return metadata["samples"] > 0
    except (ImportError, KeyError, OSError, ValueError) as error:
        print("Skip invalid split: %s (%s)" % (data_path, error))
        return False


def _find_split_paths(
    data_dir,
    data_ids,
    split,
    require_targets,
    finetune_shot=0,
):
    paths = []
    for data_id in data_ids:
        split_path = _find_split_path(
            _dataset_dir(data_dir, data_id),
            split,
            require_targets=require_targets,
            finetune_shot=finetune_shot,
        )
        if not split_path:
            continue

        if _is_valid_split(split_path, require_targets=require_targets):
            paths.append(split_path)
    return paths


def _list_supported_files(directory):
    if not os.path.isdir(directory):
        return []
    paths = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and path.lower().endswith(SUPPORTED_SPLIT_EXTENSIONS):
            paths.append(path)
    return paths


def _find_mixed_train_paths(data_dir):
    mixed_dir = os.path.join(data_dir, "mixed")
    paths = []
    for data_path in _list_supported_files(mixed_dir):
        if _is_valid_split(data_path, require_targets=False):
            paths.append(data_path)
    return paths


def _path_to_data_id(data_dir, data_path):
    rel_path = os.path.relpath(data_path, data_dir)
    parts = rel_path.split(os.sep)
    if len(parts) == 1:
        return "."
    return parts[0]


def _format_data_ids(data_ids):
    if data_ids == ["."]:
        return "."
    return ", ".join(data_ids)


def _data_tag(data_ids):
    if not data_ids:
        return "none"
    if data_ids == ["."]:
        return "single"
    return "-".join(data_ids)


def _short_tag(value, max_length=90):
    value = str(value)
    if len(value) <= max_length:
        return value
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
    return "%s-%s" % (value[:max_length - 9], digest)


def _run_hash(args, pretrain_data_ids, finetune_data_ids, timestamp, run_prefix):
    payload = [
        "timestamp=%s" % timestamp,
        "run_prefix=%s" % run_prefix,
        "stage=%s" % args.stage,
        "arch=%s" % args.model_arch,
        "model_size=%s" % args.model_size,
        "pretrain=%s" % _format_data_ids(pretrain_data_ids),
        "finetune=%s" % _format_data_ids(finetune_data_ids),
        "seed=%s" % getattr(args, "seed", ""),
        "sweep=%s" % getattr(args, "_sweep_name", ""),
    ]
    return hashlib.sha1("\n".join(payload).encode("utf-8")).hexdigest()[:8]


def _uses_parquet(data_paths):
    return any(path.lower().endswith(".parquet") for path in data_paths)


def _stage_batch_size(args, require_targets, split="train"):
    if require_targets:
        if (
            (
                split in ["val", "test"]
                or getattr(args, "finetune_method", "train") == "knn"
            )
            and int(getattr(args, "eval_batch_size", 0)) > 0
        ):
            global_batch_size = args.eval_batch_size
        else:
            global_batch_size = args.finetune_batch_size
    else:
        global_batch_size = args.pretrain_batch_size
    if (
        getattr(args, "distributed", False)
        and not (
            require_targets
            and getattr(args, "finetune_method", "train") == "knn"
        )
    ):
        return per_rank_batch_size(global_batch_size)
    return global_batch_size


def _resolve_branch_normalize(args, name):
    value = getattr(args, name, "inherit")
    if value == "inherit":
        return args.data_normalize
    return value


def _split_seed(args, split, require_targets):
    split_offsets = {"train": 0, "val": 10_000, "test": 20_000}
    stage_offset = 100_000 if require_targets else 0
    return int(args.seed) + stage_offset + split_offsets.get(split, 30_000)


def _total_samples(data_paths, require_targets):
    total = 0
    for data_path in data_paths:
        total += int(
            inspect_data_file(data_path, require_targets=require_targets)["samples"]
        )
    return total


def _fixed_random_indices(total_samples, subset_size, seed):
    subset_size = int(subset_size)
    if subset_size <= 0 or subset_size >= total_samples:
        return None
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.permutation(total_samples)[:subset_size]).tolist()


def _subset_size_from_ratio(total_samples, subset_ratio, legacy_subset_size, name):
    total_samples = int(total_samples)
    legacy_subset_size = int(legacy_subset_size)
    subset_ratio = float(subset_ratio)
    if legacy_subset_size > 0 and subset_ratio >= 1.0:
        return legacy_subset_size
    if subset_ratio <= 0.0 or subset_ratio > 1.0:
        raise ValueError("%s must be in (0, 1]" % name)
    if subset_ratio >= 1.0 or total_samples <= 0:
        return 0
    return max(1, int(np.ceil(total_samples * subset_ratio)))


def _pretrain_val_subset_ratio(args):
    legacy_ratio = getattr(args, "pretrain_subset_ratio", None)
    if legacy_ratio is not None:
        return legacy_ratio
    return getattr(args, "pretrain_val_subset_ratio", 1.0)


def _pretrain_subset_ratio_for_split(args, split):
    if split == "train":
        return getattr(args, "pretrain_train_subset_ratio", 1.0)
    if split == "val":
        return _pretrain_val_subset_ratio(args)
    return 1.0


def _load_labels_for_paths(data_paths):
    labels = [load_class_labels(data_path) for data_path in data_paths]
    if not labels:
        return np.asarray([], dtype=np.int64)
    return np.concatenate(labels).astype(np.int64, copy=False)


def _balanced_label_indices(labels, subset_size, seed):
    labels = np.asarray(labels, dtype=np.int64)
    subset_size = int(subset_size)
    if subset_size <= 0 or subset_size >= labels.size:
        return None
    rng = np.random.default_rng(int(seed))
    class_indices = []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        class_indices.append(indices.tolist())

    selected = []
    while len(selected) < subset_size:
        progressed = False
        for indices in class_indices:
            if indices and len(selected) < subset_size:
                selected.append(indices.pop())
                progressed = True
        if not progressed:
            break
    return sorted(int(index) for index in selected)


def _subset_indices_for_split(args, data_paths, split, require_targets):
    if require_targets:
        if split == "val":
            if getattr(args, "finetune_method", "train") == "knn":
                return None
            labels = _load_labels_for_paths(data_paths)
            subset_size = _subset_size_from_ratio(
                labels.size,
                getattr(args, "finetune_val_subset_ratio", 1.0),
                getattr(args, "finetune_val_subset_size", 0),
                "finetune_val_subset_ratio",
            )
        elif split == "test":
            labels = _load_labels_for_paths(data_paths)
            subset_size = _subset_size_from_ratio(
                labels.size,
                getattr(args, "finetune_test_subset_ratio", 1.0),
                getattr(args, "finetune_test_subset_size", 0),
                "finetune_test_subset_ratio",
            )
        else:
            subset_size = 0
            labels = None
        if subset_size <= 0:
            return None
        return _balanced_label_indices(
            labels,
            subset_size,
            _split_seed(args, split, require_targets),
        )

    subset_ratio = _pretrain_subset_ratio_for_split(args, split)
    if subset_ratio >= 1.0 and int(getattr(args, "pretrain_subset_size", 0)) <= 0:
        return None
    total_samples = _total_samples(data_paths, require_targets=False)
    subset_size = _subset_size_from_ratio(
        total_samples,
        subset_ratio,
        getattr(args, "pretrain_subset_size", 0),
        "pretrain_%s_subset_ratio" % split,
    )
    if subset_size <= 0:
        return None
    return _fixed_random_indices(
        total_samples,
        subset_size,
        _split_seed(args, split, require_targets),
    )


def build_dataloaders(args, device, data_dir, data_ids, require_targets):
    data_ids = _resolve_data_ids(data_dir, data_ids)
    dataloaders = {}
    target_transform = None if require_targets else DummyTarget()
    split_paths_map = {}
    active_splits = SPLIT_NAMES if require_targets else ("train", "val")
    time_data_normalize = _resolve_branch_normalize(args, "time_data_normalize")
    freq_data_normalize = _resolve_branch_normalize(args, "freq_data_normalize")
    freq_fft_source_normalize = _resolve_branch_normalize(
        args,
        "freq_fft_source_normalize",
    )
    source_time_normalize = time_data_normalize
    if args.model_arch == "freq_only" and args.input_domain == "time_masked":
        source_time_normalize = freq_fft_source_normalize

    for split in active_splits:
        split_paths_map[split] = _find_split_paths(
            data_dir,
            data_ids,
            split,
            require_targets=require_targets,
            finetune_shot=(
                getattr(args, "finetune_shot", 0)
                if require_targets
                else 0
            ),
        )
        if split == "train" and not require_targets and "mixed" in data_ids:
            split_paths_map[split].extend(_find_mixed_train_paths(data_dir))

    dataset_stats = compute_dataset_stats(
        split_paths_map.get("train", []),
        data_normalize=args.data_normalize,
        time_data_normalize=source_time_normalize,
        freq_data_normalize=freq_data_normalize,
        freq_fft_source_normalize=freq_fft_source_normalize,
        target_seq_len=_resample_target_len(args),
        input_domain=args.input_domain,
        time_length_mode=_time_length_mode(args),
        window_seconds=args.window_seconds,
        time_patch_seconds=args.time_patch_seconds,
        patch_fft_bins_per_patch=args.cnn_patch_fft_bins_per_patch,
        patch_fft_window=args.patch_fft_window,
    )

    for split in active_splits:
        data_paths = split_paths_map[split]
        if len(data_paths) == 0:
            continue
        subset_indices = _subset_indices_for_split(
            args,
            data_paths,
            split,
            require_targets,
        )
        if subset_indices is not None and is_main_process():
            if require_targets:
                print(
                    "%s split uses fixed class-balanced subset: %d/%d samples."
                    % (
                        split,
                        len(subset_indices),
                        _total_samples(data_paths, require_targets=True),
                    )
                )
            else:
                print(
                    "%s split uses fixed random subset: %d/%d samples."
                    % (
                        split,
                        len(subset_indices),
                        _total_samples(data_paths, require_targets=False),
                    )
                )

        uses_parquet = _uses_parquet(data_paths)
        num_workers = args.num_workers
        persistent_workers = (device.type == "cuda")
        parquet_cache_row_groups = 1
        if uses_parquet:
            num_workers = int(getattr(args, "parquet_num_workers", 0))
            parquet_cache_row_groups = max(
                1,
                int(getattr(args, "parquet_cache_row_groups", 2)),
            )
            persistent_workers = (device.type == "cuda" and num_workers > 0)
            if is_main_process():
                print(
                    "Parquet detected on %s split; using num_workers=%d "
                    "cache_row_groups=%d per worker."
                    % (split, num_workers, parquet_cache_row_groups)
                )

        use_train_augmentation = (
            split == "train"
            and not (
                require_targets
                and getattr(args, "finetune_method", "train") == "knn"
            )
        )
        transform = build_transform(
            data_normalize=args.data_normalize,
            time_data_normalize=source_time_normalize,
            freq_data_normalize=freq_data_normalize,
            freq_fft_source_normalize=freq_fft_source_normalize,
            augment_methods=(args.augment_methods if use_train_augmentation else []),
            jitter_std=args.augment_jitter_std,
            scale_std=args.augment_scale_std,
            shift_ratio=args.augment_shift_ratio,
            augment_probability=args.augment_probability,
            target_seq_len=_resample_target_len(args),
            dataset_stats=dataset_stats,
            input_domain=args.input_domain,
            time_length_mode=_time_length_mode(args),
            window_seconds=args.window_seconds,
            stft_window_seconds=args.stft_window_seconds,
            stft_stride_seconds=args.stft_stride_seconds,
            stft_band_edges_hz=args.stft_band_edges_hz,
            time_patch_seconds=args.time_patch_seconds,
            patch_fft_bins_per_patch=args.cnn_patch_fft_bins_per_patch,
            patch_fft_window=args.patch_fft_window,
        )
        flatten_pretrain_channels = (
            not require_targets
            and args.model_arch
            not in ["HSE"]
        )
        if args.input_domain == "fft_mag":
            collate_fn = functools.partial(
                pad_frequency_collate,
                max_freq_bins=args.freq_max_bins,
                flatten_channels=flatten_pretrain_channels,
            )
        elif args.input_domain == "time_masked":
            collate_fn = functools.partial(
                pad_time_collate,
                flatten_channels=flatten_pretrain_channels,
                repeat_channels_to_max=(
                    args.model_arch == "HSE"
                ),
            )
        elif args.input_domain == "timefreq":
            collate_fn = functools.partial(
                pad_timefreq_collate,
                max_freq_bins=args.freq_max_bins,
                flatten_channels=flatten_pretrain_channels,
            )
        elif args.input_domain == "stft":
            collate_fn = functools.partial(
                pad_stft_collate,
                flatten_channels=flatten_pretrain_channels,
            )
        elif args.input_domain == "time" and not require_targets:
            collate_fn = functools.partial(
                pad_time_collate,
                flatten_channels=flatten_pretrain_channels,
                repeat_channels_to_max=(
                    args.model_arch == "HSE"
                ),
            )
        else:
            collate_fn = None
        dataloaders[split] = build_file_dataloader(
            data_paths,
            batch_size=_stage_batch_size(args, require_targets, split=split),
            shuffle=(
                split == "train"
                and not (
                    require_targets
                    and getattr(args, "finetune_method", "train") == "knn"
                )
            ),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=persistent_workers,
            check_same_shape=False,
            require_targets=require_targets,
            transform=transform,
            target_transform=target_transform,
            collate_fn=collate_fn,
            distributed=(
                getattr(args, "distributed", False)
                and not (
                    require_targets
                    and getattr(args, "finetune_method", "train") == "knn"
                )
            ),
            parquet_cache_row_groups=parquet_cache_row_groups,
            subset_indices=subset_indices,
            return_metadata=(
                (not require_targets) and
                getattr(args, "pretrain_method", "") == "contrastive" and
                bool(getattr(args, "contrastive_diff_sr_negatives", False))
            ),
        )

    if len(dataloaders) == 0:
        raise IOError("No valid h5/parquet files found in: %s" % data_dir)
    return dataloaders, data_ids


def infer_num_classes(dataset):
    max_num_classes = 0
    for entry in dataset_entries(dataset):
        num_classes = infer_num_classes_from_file(entry["path"])
        max_num_classes = max(max_num_classes, num_classes)
    return max_num_classes


def infer_max_sequence_length(dataset):
    max_seq_len = 0
    for entry in dataset_entries(dataset):
        metadata = inspect_data_file(entry["path"], require_targets=False)
        sample_shape = metadata["x_shape"][1:]
        if len(sample_shape) == 0:
            continue
        max_seq_len = max(max_seq_len, int(max(sample_shape)))
    return max_seq_len


def infer_data_shape(args, train_loader, infer_labels=True):
    x, _ = train_loader.dataset[0]
    if isinstance(x, dict):
        shape_source = x.get("time_x", x.get("freq_x"))
        if shape_source is not None:
            args.num_channels = int(shape_source.shape[0])
            args.seq_len = int(shape_source.shape[-1])
        elif "stft_bands" in x:
            first_band = x["stft_bands"][0]
            args.num_channels = int(first_band.shape[0])
            args.seq_len = int(x.get("raw_len", first_band.shape[-1]))
        else:
            raise ValueError("Dict sample must contain time_x, freq_x, or stft_bands")
    else:
        args.num_channels = int(x.shape[0])
        args.seq_len = int(x.shape[-1])

    max_seq_len = 0
    if (
        args.model_arch in ["time_only", "freq_only", "timefreq", "stft_vit"]
        and getattr(args, "input_length_mode", "auto")
        in ["auto", "preserve"]
    ):
        max_seq_len = infer_max_sequence_length(train_loader.dataset)
        if max_seq_len > 0:
            args.seq_len = max(args.seq_len, max_seq_len)
    if (
        args.pretrain_method == "time_fft_recon" and
        int(getattr(args, "time_fft_recon_bins", 0)) == 0
    ):
        if max_seq_len <= 0:
            max_seq_len = args.seq_len
        args.time_fft_recon_bins = int(max_seq_len // 2 + 1)

    if infer_labels:
        args.num_classes = infer_num_classes(train_loader.dataset)
    else:
        args.num_classes = 0

    if args.model_arch == "unifault" and args.seq_len % args.unifault_patch_size != 0:
        raise ValueError(
            "seq_len (%d) must be divisible by unifault_patch_size (%d)"
            % (args.seq_len, args.unifault_patch_size)
        )
    if args.model_arch == "TF-ProFM" and args.seq_len != args.tf_profm_input_len:
        raise ValueError(
            "seq_len (%d) must equal tf_profm_input_len (%d)"
            % (args.seq_len, args.tf_profm_input_len)
        )
    if (
        args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]
        and getattr(args, "cnn_baseline_input_representation", "time") == "time"
        and args.seq_len != args.cnn_baseline_input_len
    ):
        raise ValueError(
            "seq_len (%d) must equal cnn_baseline_input_len (%d)"
            % (args.seq_len, args.cnn_baseline_input_len)
        )
    if (
        args.model_arch == "SimpleTransformer"
        and getattr(args, "cnn_baseline_input_representation", "time") == "time"
        and args.seq_len != args.cnn_baseline_input_len
    ):
        raise ValueError(
            "seq_len (%d) must equal cnn_baseline_input_len (%d)"
            % (args.seq_len, args.cnn_baseline_input_len)
        )
    if args.model_arch == "LSTM" and args.seq_len != args.lstm_input_len:
        raise ValueError(
            "seq_len (%d) must equal lstm_input_len (%d)"
            % (args.seq_len, args.lstm_input_len)
        )
    if args.model_arch == "MOMENT" and args.seq_len != args.moment_input_len:
        raise ValueError(
            "seq_len (%d) must equal moment_input_len (%d)"
            % (args.seq_len, args.moment_input_len)
        )
    if args.model_arch == "GPT4TS":
        patch_num = gpt4ts_patch_count(
            args.seq_len,
            args.gpt4ts_patch_size,
            args.gpt4ts_stride,
        )
        if patch_num > 1024:
            raise ValueError(
                "GPT4TS input length %d produces %d tokens, exceeding "
                "the GPT-2 limit of 1024"
                % (args.seq_len, patch_num)
            )
    if (
        args.model_arch == "C-Transformer"
        and args.seq_len != args.c_transformer_input_len
    ):
        raise ValueError(
            "seq_len (%d) must equal c_transformer_input_len (%d)"
            % (args.seq_len, args.c_transformer_input_len)
        )


def _check_required_splits(dataloaders, role):
    if "train" not in dataloaders:
        raise ValueError("%s requires a train split" % role)
    if "val" not in dataloaders:
        raise ValueError("%s requires a val split" % role)


def _knn_reference_split(args):
    return str(getattr(args, "knn_reference_split", "val"))


def _check_knn_splits(args, dataloaders, role):
    reference_split = _knn_reference_split(args)
    if reference_split not in dataloaders:
        raise ValueError(
            "%s KNN requires a %s reference split"
            % (role, reference_split)
        )


def _ensure_test_split(dataloaders, role):
    if "test" not in dataloaders:
        print("%s has no test split; validation split will also be used for testing." % role)
        dataloaders["test"] = dataloaders["val"]


def make_run_dirs(args, pretrain_data_ids, finetune_data_ids):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_run_dir = str(getattr(args, "output_run_dir", "") or "").strip()
    requested_run_name = str(getattr(args, "run_name", "") or "").strip()
    sweep_name = str(getattr(args, "_sweep_name", "") or "").strip()
    if requested_run_name:
        run_prefix = safe_tag(requested_run_name)
    elif sweep_name:
        run_prefix = safe_tag(sweep_name)
    else:
        run_prefix = safe_tag("%s_%s_%s" % (args.stage, args.model_arch, args.model_size))
    run_prefix = _short_tag(run_prefix, max_length=72)
    if output_run_dir:
        digest = ""
        args.run_dir = os.path.normpath(output_run_dir)
        args.run_name = os.path.basename(args.run_dir)
        args.arch_output_dir = os.path.dirname(args.run_dir)
    elif getattr(args, "fixed_run_name", False):
        digest = ""
        run_name = run_prefix
        args.run_name = run_name
        args.arch_output_dir = os.path.join(args.output_dir, args.model_arch)
        args.run_dir = os.path.join(args.arch_output_dir, run_name)
    else:
        digest = _run_hash(
            args,
            pretrain_data_ids,
            finetune_data_ids,
            timestamp,
            run_prefix,
        )
        run_name = "%s-%s" % (run_prefix, digest)
        args.run_name = run_name
        args.arch_output_dir = os.path.join(args.output_dir, args.model_arch)
        args.run_dir = os.path.join(args.arch_output_dir, run_name)
    args.pretrain_dir = os.path.join(args.run_dir, "pretrain")
    args.finetune_dir = os.path.join(args.run_dir, "finetune")
    if getattr(args, "save_logs", True):
        os.makedirs(args.pretrain_dir, exist_ok=True)
        os.makedirs(args.finetune_dir, exist_ok=True)
        write_run_info(
            args,
            os.path.join(args.run_dir, "run_info.txt"),
            extra_lines=[
                "run_name: %s" % args.run_name,
                "run_prefix: %s" % run_prefix,
                "run_hash: %s" % digest,
                "arch_output_dir: %s" % args.arch_output_dir,
                "pretrain_data_ids: %s" % _format_data_ids(pretrain_data_ids),
                "finetune_data_ids: %s" % _format_data_ids(finetune_data_ids),
            ],
        )


def print_run_summary(args, role, dataloaders, device, data_dir, data_ids,
                      init_checkpoint=""):
    num_classes_text = "n/a" if args.num_classes <= 0 else str(args.num_classes)

    print("%s summary:" % role)
    print("  Device: %s" % device)
    if getattr(args, "distributed", False):
        print("  Distributed: world_size=%d local_batch_size=%d" % (
            get_world_size(),
            _stage_batch_size(args, role == "Fine-tuning", split="train"),
        ))
    print("  Precision: %s" % precision_summary(args, device))
    print("  Data dir: %s" % data_dir)
    print("  Data ids: %s" % _format_data_ids(data_ids))
    if role.startswith("Fine-tuning"):
        if getattr(args, "finetune_method", "train") == "knn":
            reference_split = _knn_reference_split(args)
            reference_text = reference_split
            if reference_split == "train":
                finetune_shot = int(getattr(args, "finetune_shot", 0))
                if finetune_shot > 0:
                    reference_text = "train_%dshot" % finetune_shot
            print(
                "  KNN splits: reference=%s query=test"
                % reference_text
            )
        else:
            finetune_shot = int(getattr(args, "finetune_shot", 0))
            shot_text = "%d-shot" % finetune_shot if finetune_shot > 0 else "legacy"
            print("  Fine-tune train split: %s" % shot_text)
    print("  Splits: %s" % ", ".join(sorted(dataloaders.keys())))
    input_parts = [
        "arch=%s" % args.model_arch,
        "channels=%d" % args.num_channels,
        "seq_len=%d" % args.seq_len,
        "num_classes=%s" % num_classes_text,
    ]
    if args.model_arch == "unifault":
        input_parts.append("unifault_patch_size=%d" % args.unifault_patch_size)
        input_parts.append("unifault_resample_len=%d" % args.unifault_resample_len)
    if args.model_arch == "TF-ProFM":
        input_parts.append("tf_profm_input_len=%d" % args.tf_profm_input_len)
        input_parts.append("tf_profm_patch_len=%d" % args.tf_profm_patch_len)
        input_parts.append("tf_profm_num_patches=%d" % args.tf_profm_num_patches)
    if args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        input_parts.append(
            "cnn_baseline_input_len=%d" % args.cnn_baseline_input_len
        )
        input_parts.append(
            "cnn_baseline_input_representation=%s"
            % args.cnn_baseline_input_representation
        )
        input_parts.append(
            "cnn_baseline_pool_bins=%d" % args.cnn_baseline_pool_bins
        )
    if args.model_arch == "SimpleTransformer":
        input_parts.extend([
            "cnn_baseline_input_len=%d" % args.cnn_baseline_input_len,
            "cnn_baseline_input_representation=%s"
            % args.cnn_baseline_input_representation,
            "simple_transformer_patch_size=%d"
            % args.simple_transformer_patch_size,
            "stft_patch=%dx%d"
            % (args.stft_patch_freq_bins, args.stft_patch_time_frames),
        ])
    if args.model_arch == "LSTM":
        input_parts.append("lstm_input_len=%d" % args.lstm_input_len)
    if args.model_arch == "MOMENT":
        input_parts.append("moment_input_len=%d" % args.moment_input_len)
    if args.model_arch == "GPT4TS":
        input_parts.append(
            "gpt4ts_tokens=%d"
            % gpt4ts_patch_count(
                args.seq_len,
                args.gpt4ts_patch_size,
                args.gpt4ts_stride,
            )
        )
    if args.model_arch == "C-Transformer":
        input_parts.append(
            "c_transformer_input_len=%d" % args.c_transformer_input_len
        )
    if args.model_arch == "HSE":
        input_parts.append("variable_length=true")
    if args.model_arch == "FISHER":
        input_parts.append("variable_length=true")
    if args.model_arch == "short_window_adapted_fisher":
        input_parts.append("variable_length=true")
    print("  Input: %s" % " ".join(input_parts))
    print(
        "  Model: arch=%s size=%s embed_dim=%d heads=%d depth=%d contrastive_projection_dim=%d"
        % (
            args.model_arch,
            args.model_size,
            args.embed_dim,
            args.heads,
            args.depth,
            args.contrastive_projection_dim,
        )
    )
    if args.model_arch in ["time_only", "freq_only", "timefreq", "stft_vit"]:
        if args.model_arch in ["time_only", "timefreq"]:
            print(
                "  Time branch: time_patch_seconds=%.6f attention=%s layers=%d"
                % (
                    args.time_patch_seconds,
                    getattr(args, "time_patch_attention", "lipm_mhsa"),
                    args.time_transformer_layers,
                )
            )
        if args.model_arch == "timefreq":
            print(
                "  Time-frequency fusion: %s"
                % getattr(args, "timefreq_fusion", "concat")
            )
        if args.model_arch in ["freq_only", "timefreq"]:
            print(
                "  Frequency branch: tokenizer=%s layers=%d drop_dc=True freq_max_bins=%d freq_tail_stats=%s freq_position_encoding=%s"
                % (
                    getattr(args, "freq_tokenizer", "global_fft"),
                    args.freq_transformer_layers,
                    args.freq_max_bins,
                    bool(getattr(args, "freq_tail_stats", True)),
                    getattr(args, "freq_position_encoding", "additive_log_sincos"),
                )
            )
            if (
                getattr(args, "freq_tokenizer", "global_fft") == "global_fft"
                and getattr(args, "freq_position_encoding", "additive_log_sincos")
                == "harmonic_pope"
            ):
                print(
                    "  Harmonic PoPE: harmonics=%s sigma=%.4g rope_base=%.4g"
                    % (
                        getattr(args, "freq_pope_harmonics", "2,3,4,5"),
                        float(getattr(args, "freq_pope_sigma", 0.08)),
                        float(getattr(args, "freq_rope_base", 10000.0)),
                    )
                )
            if getattr(args, "freq_tokenizer", "global_fft") == "patch_fft":
                print(
                    "  Patch FFT: window=%s log_magnitude=%s queries=%d"
                    % (
                        getattr(args, "patch_fft_window", "rect"),
                        str(getattr(args, "patch_fft_log_magnitude", True)),
                        int(getattr(args, "patch_fft_num_queries", 1)),
                    )
                )
            if getattr(args, "freq_tokenizer", "global_fft") == "fft_patch_conv":
                print(
                    "  FFT patch tokenizer: freq_patch_size=%d projection=%s include_log_position=%s"
                    % (
                        int(getattr(args, "freq_patch_size", 16)),
                        str(getattr(args, "freq_patch_projection", "conv")),
                        bool(
                            getattr(
                                args,
                                "freq_patch_include_log_position",
                                True,
                            )
                        ),
                    )
                )
        if args.model_arch == "stft_vit":
            print(
                "  STFT-ViT: window=%.6f stride=%.6f bands=%s patch=%dx%d cls=%d layers=%d"
                % (
                    args.stft_window_seconds,
                    args.stft_stride_seconds,
                    args.stft_band_edges_hz,
                    args.stft_patch_freq_bins,
                    args.stft_patch_time_frames,
                    args.stft_cls_tokens,
                    args.stft_transformer_layers,
                )
            )
        print("  Ablation mode: %s" % args.model_arch)
    if args.model_arch == "TF-ProFM":
        print(
            "  TF-ProFM: len=%d patch=%d num_patches=%d d_model=%d layers=%d heads=%d feature_dim=%d"
            % (
                args.tf_profm_input_len,
                args.tf_profm_patch_len,
                args.tf_profm_num_patches,
                args.tf_profm_d_model,
                args.tf_profm_layers,
                args.tf_profm_heads,
                args.tf_profm_feature_dim,
            )
        )
    if args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        print(
            "  %s: representation=%s len=%d embedding_dim=%d "
            "pool_bins=%d channel_fusion=mean"
            % (
                args.model_arch,
                args.cnn_baseline_input_representation,
                args.cnn_baseline_input_len,
                args.cnn_baseline_embedding_dim,
                args.cnn_baseline_pool_bins,
            )
        )
    if args.model_arch == "SimpleTransformer":
        print(
            "  SimpleTransformer: representation=%s len=%d patch=%d "
            "d_model=%d layers=%d heads=%d stft_patch=%dx%d "
            "pooling=mean no_cls"
            % (
                args.cnn_baseline_input_representation,
                args.cnn_baseline_input_len,
                args.simple_transformer_patch_size,
                args.simple_transformer_d_model,
                args.simple_transformer_layers,
                args.simple_transformer_heads,
                args.stft_patch_freq_bins,
                args.stft_patch_time_frames,
            )
        )
    if args.model_arch == "LSTM":
        print(
            "  LSTM: len=%d patch=%d num_patches=%d d_model=%d "
            "layers=%d feature_dim=%d channel_fusion=mean"
            % (
                args.lstm_input_len,
                args.lstm_patch_len,
                args.lstm_num_patches,
                args.lstm_d_model,
                args.lstm_layers,
                args.lstm_feature_dim,
            )
        )
    if args.model_arch == "MOMENT":
        print(
            "  MOMENT: checkpoint=%s len=%d reduction=mean "
            "freeze_backbone=%s gradient_checkpointing=%s"
            % (
                args.moment_hf_model,
                args.moment_input_len,
                bool(args.moment_freeze_backbone),
                bool(args.moment_gradient_checkpointing),
            )
        )
    if args.model_arch == "GPT4TS":
        print(
            "  GPT4TS: checkpoint=%s patch=%d stride=%d tokens=%d "
            "gpt_layers=%d channel_patch_fusion=concat"
            % (
                args.gpt4ts_hf_model,
                args.gpt4ts_patch_size,
                args.gpt4ts_stride,
                gpt4ts_patch_count(
                    args.seq_len,
                    args.gpt4ts_patch_size,
                    args.gpt4ts_stride,
                ),
                args.gpt4ts_layers,
            )
        )
    if args.model_arch == "C-Transformer":
        print(
            "  C-Transformer: len=%d cnn_channels=%s kernels=%s strides=%s "
            "d_model=%d layers=%d heads=%d channel_fusion=mean"
            % (
                args.c_transformer_input_len,
                args.c_transformer_cnn_channels,
                args.c_transformer_kernel_sizes,
                args.c_transformer_strides,
                args.c_transformer_d_model,
                args.c_transformer_layers,
                args.c_transformer_heads,
            )
        )
    if args.model_arch == "HSE":
        print(
            "  HSE: len=variable patch_L=%d patch_C=%d num_patches=%d "
            "embed_dim=%d layers=%d heads=%d"
            % (
                args.hse_patch_size_l,
                args.hse_patch_size_c,
                args.hse_num_patches,
                args.embed_dim,
                args.depth,
                args.heads,
            )
        )
    if args.model_arch == "FISHER":
        print(
            "  Official FISHER: size=%s checkpoint=%s STFT window=%.4fs hop=%.4fs "
            "max_time_frames=%d feature_pooling=band_mean embed_dim=%d "
            "freeze_backbone=%s"
            % (
                args.fisher_size,
                args.fisher_hf_model,
                args.fisher_stft_window_seconds,
                args.fisher_stft_hop_seconds,
                args.fisher_max_time_frames,
                args.embed_dim,
                bool(args.fisher_freeze_backbone),
            )
        )
    if args.model_arch == "short_window_adapted_fisher":
        print(
            "  Short-window adapted-FISHER: STFT window=%.4fs hop=%.4fs "
            "spectrogram=%dx%d patch=%dx%d tokens=%d "
            "embed_dim=%d layers=%d heads=%d"
            % (
                args.fisher_stft_window_seconds,
                args.fisher_stft_hop_seconds,
                args.fisher_freq_max_bins,
                args.fisher_target_time_frames,
                args.fisher_patch_freq_size,
                args.fisher_patch_time_size,
                (
                    (
                        int(args.fisher_freq_max_bins)
                        + int(args.fisher_patch_freq_size)
                        - 1
                    )
                    // int(args.fisher_patch_freq_size)
                    * (
                        int(args.fisher_target_time_frames)
                        // int(args.fisher_patch_time_size)
                    )
                ),
                args.fisher_embed_dim,
                args.fisher_depth,
                args.fisher_heads,
            )
        )
    effective_augment_methods = args.augment_methods
    if getattr(args, "finetune_method", "train") == "knn":
        effective_augment_methods = []
    print(
        "  Data transform: data_normalize=%s time_data_normalize=%s freq_fft_source_normalize=%s freq_data_normalize=%s augment_methods=%s"
        % (
            args.data_normalize,
            _resolve_branch_normalize(args, "time_data_normalize"),
            _resolve_branch_normalize(args, "freq_fft_source_normalize"),
            _resolve_branch_normalize(args, "freq_data_normalize"),
            ",".join(effective_augment_methods) if effective_augment_methods else "none",
        )
    )
    print(
        "  Input length: mode=%s target_len=%d effective_window_seconds=%.6g"
        % (
            getattr(args, "input_length_mode", "auto"),
            _resample_target_len(args),
            float(args.window_seconds),
        )
    )
    print(
        "  Batch size: pretrain=%d finetune=%d eval=%d current_train=%d"
        % (
            args.pretrain_batch_size,
            args.finetune_batch_size,
            args.eval_batch_size if args.eval_batch_size > 0 else args.finetune_batch_size,
            _stage_batch_size(
                args,
                role.startswith("Fine-tuning"),
                split="train",
            ),
        )
    )
    if role.startswith("Fine-tuning"):
        finetune_method = getattr(args, "finetune_method", "train")
        if finetune_method == "knn":
            print(
                "  Fine-tune method: KNN reference=%s query=test k=%d"
                % (
                    _knn_reference_split(args),
                    int(getattr(args, "knn_neighbors", 5)),
                )
            )
        else:
            print("  Fine-tune method: trained neural classifier")
    print(
        "  Fixed subset ratios: pretrain_train=%.4g pretrain_val=%.4g finetune_val=%.4g finetune_test=%.4g"
        % (
            float(getattr(args, "pretrain_train_subset_ratio", 1.0)),
            float(_pretrain_val_subset_ratio(args)),
            float(getattr(args, "finetune_val_subset_ratio", 1.0)),
            float(getattr(args, "finetune_test_subset_ratio", 1.0)),
        )
    )
    print(
        "  Optim: pretrain_lr=%.4g pretrain_weight_decay=%.4g scheduler=%s warmup_ratio=%.2f "
        "finetune_lr=%.4g backbone_lr_scale=%.4g finetune_weight_decay=%.4g grad_clip=%.2f"
        % (
            args.lr,
            args.weight_decay,
            args.lr_scheduler,
            args.warmup_ratio,
            args.finetune_lr,
            args.finetune_backbone_lr_scale,
            args.finetune_weight_decay,
            args.gradient_clip_val,
        )
    )
    if args.model_arch == "timefreq" and args.pretrain_method == "contrastive":
        print(
            "  Branch self contrast: time_shift_weight=%.4g freq_scale_weight=%.4g"
            % (
                float(getattr(args, "time_self_contrast_weight", 0.0)),
                float(getattr(args, "freq_self_contrast_weight", 0.0)),
            )
        )
    if role == "Fine-tuning":
        init_text = init_checkpoint if init_checkpoint else "random initialization"
        print("  Init: %s" % init_text)
    if args.model_arch == "unifault":
        print("  UniFault resample len: %s" % args.unifault_resample_len)
    if args.model_arch == "TF-ProFM":
        print("  TF-ProFM resample len: %s" % args.tf_profm_input_len)
    if args.model_arch in ["WDCNN", "QCNN", "SimpleCNN"]:
        print(
            "  %s input len: %s (resample short, truncate long)"
            % (args.model_arch, args.cnn_baseline_input_len)
        )
    if args.model_arch == "SimpleTransformer":
        print(
            "  SimpleTransformer input len: %s "
            "(resample short, truncate long)"
            % args.cnn_baseline_input_len
        )
    if args.model_arch == "LSTM":
        print(
            "  LSTM input len: %s (resample short, truncate long)"
            % args.lstm_input_len
        )
    if args.model_arch == "MOMENT":
        print(
            "  MOMENT input len: %s (all samples linearly resampled)"
            % args.moment_input_len
        )
    if args.model_arch == "GPT4TS":
        print(
            "  GPT4TS input length: %s (native length preserved)"
            % args.seq_len
        )
    if args.model_arch == "C-Transformer":
        print(
            "  C-Transformer input len: %s "
            "(resample short, truncate long)"
            % args.c_transformer_input_len
        )
    if args.model_arch == "HSE":
        print(
            "  HSE input length: variable "
            "(no resampling; random patches use valid time_mask)"
        )
    if args.model_arch == "FISHER":
        print(
            "  Official FISHER input length: variable "
            "(no resampling; sampling rate is derived from raw_len/%.6gs)"
            % float(args.window_seconds)
        )
    if args.model_arch == "short_window_adapted_fisher":
        print(
            "  Short-window adapted-FISHER input length: variable "
            "(no resampling; sampling rate is derived from raw_len/%.6gs)"
            % float(args.window_seconds)
        )
    print("  Output: %s" % args.run_dir)
    if role.startswith("Fine-tuning"):
        print("  Fine-tune output: %s" % args.finetune_dir)


def print_dataset_summary(role, data_dir, dataloaders):
    print("%s dataset summary:" % role)
    for split in SPLIT_NAMES:
        if split not in dataloaders:
            continue

        dataset = dataloaders[split].dataset
        total_samples = 0
        sample_x, sample_y = dataset[0]
        if isinstance(sample_x, dict):
            transformed_x_shape = {
                key: tuple(value.shape)
                for key, value in sample_x.items()
                if hasattr(value, "shape")
            }
        else:
            transformed_x_shape = tuple(sample_x.shape)
        transformed_y_shape = tuple(sample_y.shape) if hasattr(sample_y, "shape") else ()

        print("  %s:" % split)
        print(
            "    transformed sample: x_shape=%s | y_shape=%s"
            % (transformed_x_shape, transformed_y_shape)
        )

        for entry in dataset_entries(dataset):
            metadata = inspect_data_file(entry["path"], require_targets=False)
            total_samples += entry["samples"]
            print(
                "    %s | format=%s | samples=%s | x_shape=%s | y_shape=%s | file=%s"
                % (
                    _path_to_data_id(data_dir, entry["path"]),
                    metadata["format"],
                    entry["samples"],
                    metadata["x_shape"],
                    metadata["y_shape"],
                    entry["path"],
                )
            )

        print("    total samples=%d" % total_samples)


def save_run_args(args):
    if not getattr(args, "save_logs", True):
        print("Run artifact saving disabled (--no_save_logs); skip args.yaml and checkpoints.")
        return
    args_yaml_path = os.path.join(args.run_dir, "args.yaml")
    save_args_yaml(
        args,
        args_yaml_path,
        exclude=[
            "run_dir",
            "arch_output_dir",
            "pretrain_dir",
            "finetune_dir",
            "seq_len",
            "num_channels",
            "num_classes",
            "embed_dim",
            "heads",
            "depth",
            "input_domain",
            "_device_ids",
            "_sweep_index",
            "_sweep_total",
            "_sweep_name",
        ],
    )
    print("Saved args: %s" % args_yaml_path)


def resolve_pretrained_path(args):
    pretrained_path = str(getattr(args, "pretrained_path", "") or "").strip()
    pretrained_run = str(getattr(args, "pretrained_run", "") or "").strip()
    selector = str(getattr(args, "pretrained_checkpoint", "best") or "best").strip()

    if pretrained_path and pretrained_run:
        raise ValueError(
            "Use either --pretrained_path or --pretrained_run, not both."
        )
    if pretrained_path:
        if not os.path.isfile(pretrained_path):
            raise IOError("Pretrained checkpoint not found: %s" % pretrained_path)
        return pretrained_path
    if not pretrained_run:
        return ""

    pretrain_dir = os.path.join(
        args.output_dir,
        args.model_arch,
        pretrained_run,
        "pretrain",
    )
    if selector == "best":
        checkpoint_path = os.path.join(pretrain_dir, "best_pretrain.pt")
    elif selector == "latest":
        checkpoint_path = os.path.join(pretrain_dir, "latest_pretrain.pt")
    elif selector.startswith("epoch:"):
        epoch_text = selector.split(":", 1)[1].strip()
        try:
            epoch = int(epoch_text)
        except ValueError:
            raise ValueError(
                "--pretrained_checkpoint epoch selector must be epoch:N, got %s"
                % selector
            )
        if epoch <= 0:
            raise ValueError(
                "--pretrained_checkpoint epoch must be positive, got %d" % epoch
            )
        checkpoint_path = os.path.join(
            pretrain_dir,
            "checkpoints",
            "epoch_%03d.pt" % epoch,
        )
    else:
        raise ValueError(
            "--pretrained_checkpoint must be best, latest, or epoch:N, got %s"
            % selector
        )

    if not os.path.isfile(checkpoint_path):
        raise IOError("Pretrained checkpoint not found: %s" % checkpoint_path)
    return checkpoint_path


def _finetune_subdir(root_dir, data_id, split_outputs):
    if not split_outputs:
        return root_dir
    return os.path.join(root_dir, safe_tag(data_id))


def _write_finetune_dataset_info(args, data_id, data_ids, output_dir):
    if not is_main_process():
        return
    if not getattr(args, "save_logs", True):
        return
    os.makedirs(output_dir, exist_ok=True)
    write_run_info(
        args,
        os.path.join(output_dir, "run_info.txt"),
        extra_lines=[
            "finetune_dataset_id: %s" % data_id,
            "finetune_data_ids_this_run: %s" % _format_data_ids(data_ids),
            "finetune_output_dir: %s" % output_dir,
        ],
    )


def run_finetune_for_dataset(args, device, data_id, split_outputs, pretrained_path):
    finetune_loaders, resolved_ids = build_dataloaders(
        args,
        device,
        args.finetune_data_dir,
        [data_id],
        require_targets=True,
    )
    use_knn = getattr(args, "finetune_method", "train") == "knn"
    if use_knn:
        _check_knn_splits(
            args,
            finetune_loaders,
            "Fine-tuning %s" % data_id,
        )
    else:
        _check_required_splits(finetune_loaders, "Fine-tuning %s" % data_id)
    _ensure_test_split(finetune_loaders, "Fine-tuning %s" % data_id)

    original_finetune_dir = args.finetune_dir
    original_finetune_data_ids = args.finetune_data_ids
    args.finetune_dir = _finetune_subdir(original_finetune_dir, data_id, split_outputs)
    args.finetune_data_ids = resolved_ids
    _write_finetune_dataset_info(args, data_id, resolved_ids, args.finetune_dir)
    barrier()

    shape_loader = (
        finetune_loaders[_knn_reference_split(args)]
        if use_knn
        else finetune_loaders["train"]
    )
    infer_data_shape(args, shape_loader, infer_labels=True)
    if is_main_process():
        print_run_summary(
            args,
            "Fine-tuning [%s]" % data_id,
            finetune_loaders,
            device,
            args.finetune_data_dir,
            resolved_ids,
            init_checkpoint=pretrained_path,
        )
        print_dataset_summary(
            "Fine-tuning [%s]" % data_id,
            args.finetune_data_dir,
            finetune_loaders,
        )

    result = train_finetuning(
        args,
        finetune_loaders.get("train"),
        finetune_loaders.get("val"),
        finetune_loaders.get("test"),
        device,
        pretrained_path=pretrained_path,
    )

    args.finetune_dir = original_finetune_dir
    args.finetune_data_ids = original_finetune_data_ids
    return result


def run(args):
    init_distributed(args)
    try:
        set_seed(args.seed + int(getattr(args, "rank", 0)))
        apply_model_config(args)
        configure_model_arch(args)
        device = select_device(args)
        if args.stage in ["finetune", "all"]:
            pretrained_path = resolve_pretrained_path(args)
        else:
            pretrained_path = ""

        pretrain_loaders = None
        pretrain_data_ids = []
        if args.stage in ["pretrain", "all"]:
            pretrain_loaders, pretrain_data_ids = build_dataloaders(
                args,
                device,
                args.pretrain_data_dir,
                args.pretrain_data_ids,
                require_targets=False,
            )
            args.pretrain_data_ids = pretrain_data_ids
            _check_required_splits(pretrain_loaders, "Pretraining")

        finetune_data_ids = []
        if args.stage in ["finetune", "all"]:
            finetune_data_ids = _resolve_data_ids(
                args.finetune_data_dir,
                args.finetune_data_ids,
            )
            args.finetune_data_ids = finetune_data_ids

        if is_main_process():
            make_run_dirs(args, pretrain_data_ids, finetune_data_ids)
            save_run_args(args)
            run_paths = {
                "run_name": args.run_name,
                "arch_output_dir": args.arch_output_dir,
                "run_dir": args.run_dir,
                "pretrain_dir": args.pretrain_dir,
                "finetune_dir": args.finetune_dir,
            }
        else:
            run_paths = None
        run_paths = broadcast_object(run_paths, src=0)
        for key, value in run_paths.items():
            setattr(args, key, value)
        barrier()

        if pretrain_loaders is not None:
            infer_data_shape(args, pretrain_loaders["train"], infer_labels=False)
            if is_main_process():
                print_run_summary(
                    args,
                    "Pretraining",
                    pretrain_loaders,
                    device,
                    args.pretrain_data_dir,
                    pretrain_data_ids,
                    init_checkpoint="",
                )
                print_dataset_summary(
                    "Pretraining",
                    args.pretrain_data_dir,
                    pretrain_loaders,
                )
            result = train_pretraining(
                args,
                pretrain_loaders["train"],
                pretrain_loaders.get("val"),
                device,
            )
            pretrained_path = result["best_path"] or pretrained_path

        if args.stage in ["finetune", "all"]:
            split_outputs = (
                len(finetune_data_ids) > 1
                or bool(getattr(args, "finetune_dataset_subdirs", False))
            )
            for finetune_id in finetune_data_ids:
                run_finetune_for_dataset(
                    args,
                    device,
                    finetune_id,
                    split_outputs,
                    pretrained_path,
                )
    finally:
        cleanup_distributed()
