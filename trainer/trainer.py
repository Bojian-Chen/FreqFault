import datetime
import os

import h5py
import torch

from trainer.fine_tuning_trainer import train_finetuning
from trainer.pretraining_trainer import train_pretraining
from utils.config import save_args_yaml
from utils.data_loader import MultiH5Dataset
from utils.data_loader import build_h5_dataloader
from utils.data_loader import build_transform
from utils.precision import precision_summary
from utils.seed import set_seed


MODEL_CONFIGS = {
    "tiny": {
        "embed_dim": 128,
        "heads": 4,
        "depth": 4,
        "projection_dim": 16,
    },
    "small": {
        "embed_dim": 256,
        "heads": 8,
        "depth": 8,
        "projection_dim": 32,
    },
    "base": {
        "embed_dim": 512,
        "heads": 12,
        "depth": 16,
        "projection_dim": 16,
    },
}

SPLIT_FILES = {
    "train": "train.h5",
    "val": "val.h5",
    "test": "test.h5",
}


def apply_model_config(args):
    config = MODEL_CONFIGS[args.model_size]
    for key, value in config.items():
        setattr(args, key, value)


def select_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _data_dir_has_splits(data_dir):
    return any(
        os.path.isfile(os.path.join(data_dir, file_name))
        for file_name in SPLIT_FILES.values()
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
        raise IOError("No dataset folders with h5 splits found in: %s" % data_dir)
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


def _is_valid_h5_split(h5_path):
    try:
        with h5py.File(h5_path, "r") as h5_file:
            if "x" not in h5_file or "y" not in h5_file:
                return False
            if h5_file["x"].shape[0] != h5_file["y"].shape[0]:
                return False
            return h5_file["x"].shape[0] > 0
    except OSError:
        return False


def _find_split_paths(data_dir, data_ids, split):
    file_name = SPLIT_FILES[split]
    paths = []

    for data_id in data_ids:
        h5_path = os.path.join(_dataset_dir(data_dir, data_id), file_name)
        if os.path.isfile(h5_path):
            if _is_valid_h5_split(h5_path):
                paths.append(h5_path)
            else:
                print("Skip invalid h5 split: %s" % h5_path)

    return paths


def _dataset_h5_paths(dataset):
    if isinstance(dataset, MultiH5Dataset):
        return dataset.h5_paths
    return [dataset.h5_path]


def _path_to_data_id(data_dir, h5_path):
    rel_path = os.path.relpath(h5_path, data_dir)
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


def build_dataloaders(args, device, data_dir, data_ids):
    data_ids = _resolve_data_ids(data_dir, data_ids)

    dataloaders = {}
    for split in SPLIT_FILES:
        h5_paths = _find_split_paths(data_dir, data_ids, split)
        if len(h5_paths) == 0:
            continue

        transform = build_transform(
            normalize_per_sample=args.normalize_per_sample,
            augment=(split == "train" and args.augment),
            jitter_std=args.jitter_std,
            scale_std=args.scale_std,
            shift_ratio=args.shift_ratio,
            augment_probability=args.augment_probability,
            target_seq_len=args.target_seq_len,
            augment_methods=args.augment_methods,
        )

        dataloaders[split] = build_h5_dataloader(
            h5_paths,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            strict_keys=False,
            check_same_shape=False,
            transform=transform,
        )

    if len(dataloaders) == 0:
        raise IOError("No h5 files found in: %s" % data_dir)
    return dataloaders, data_ids


def infer_num_classes(dataset):
    max_label = None
    for h5_path in _dataset_h5_paths(dataset):
        with h5py.File(h5_path, "r") as h5_file:
            labels = h5_file["y"][:]
            if labels.ndim > 1 and labels.shape[-1] > 1:
                return int(labels.shape[-1])
            current_max = int(labels.max())
            max_label = current_max if max_label is None else max(max_label, current_max)

    if max_label is None:
        raise ValueError("Could not infer num_classes from labels")
    return max_label + 1


def infer_data_shape(args, train_loader):
    x, _ = train_loader.dataset[0]
    args.num_channels = int(x.shape[0])
    args.seq_len = int(x.shape[-1])
    args.num_classes = infer_num_classes(train_loader.dataset)

    if args.seq_len % args.patch_size != 0:
        raise ValueError(
            "seq_len (%d) must be divisible by patch_size (%d)"
            % (args.seq_len, args.patch_size)
        )


def _check_required_splits(dataloaders, role):
    if "train" not in dataloaders:
        raise ValueError("%s requires a train split" % role)
    if "val" not in dataloaders:
        raise ValueError("%s requires a val split" % role)


def _ensure_test_split(dataloaders, role):
    if "test" not in dataloaders:
        print("%s has no test split; validation split will also be used for testing." % role)
        dataloaders["test"] = dataloaders["val"]


def make_run_dirs(args, pretrain_data_ids, finetune_data_ids):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.stage == "pretrain":
        data_tag = "pre_%s" % _data_tag(pretrain_data_ids)
    elif args.stage == "finetune":
        data_tag = "ft_%s" % _data_tag(finetune_data_ids)
    else:
        data_tag = "pre_%s_ft_%s" % (
            _data_tag(pretrain_data_ids),
            _data_tag(finetune_data_ids),
        )

    run_name = "%s_%s_%s_%s" % (
        args.stage,
        args.model_size,
        data_tag,
        timestamp,
    )
    args.run_dir = os.path.join(args.output_dir, run_name)
    args.pretrain_dir = os.path.join(args.run_dir, "pretrain")
    args.finetune_dir = os.path.join(args.run_dir, "finetune")
    os.makedirs(args.pretrain_dir, exist_ok=True)
    os.makedirs(args.finetune_dir, exist_ok=True)


def print_run_summary(args, role, dataloaders, device, data_dir, data_ids):
    print("%s summary:" % role)
    print("  Device: %s" % device)
    print("  Precision: %s" % precision_summary(args, device))
    print("  Data dir: %s" % data_dir)
    print("  Data ids: %s" % _format_data_ids(data_ids))
    print("  Splits: %s" % ", ".join(sorted(dataloaders.keys())))
    print(
        "  Input: channels=%d seq_len=%d patch_size=%d num_classes=%d"
        % (args.num_channels, args.seq_len, args.patch_size, args.num_classes)
    )
    print(
        "  Model: %s embed_dim=%d heads=%d depth=%d projection_dim=%d"
        % (
            args.model_size,
            args.embed_dim,
            args.heads,
            args.depth,
            args.projection_dim,
        )
    )
    print(
        "  Data transform: normalize_per_sample=%s train_augment=%s augment_methods=%s"
        % (
            args.normalize_per_sample,
            args.augment,
            ",".join(args.augment_methods) if args.augment_methods else "none",
        )
    )
    print("  Target seq len: %s" % args.target_seq_len)
    print("  Output: %s" % args.run_dir)


def print_dataset_summary(role, data_dir, dataloaders):
    print("%s dataset summary:" % role)
    for split in ["train", "val", "test"]:
        if split not in dataloaders:
            continue

        total_samples = 0
        sample_x, sample_y = dataloaders[split].dataset[0]
        transformed_x_shape = tuple(sample_x.shape)
        transformed_y_shape = tuple(sample_y.shape) if hasattr(sample_y, "shape") else ()

        print("  %s:" % split)
        print(
            "    transformed sample: x_shape=%s | y_shape=%s"
            % (transformed_x_shape, transformed_y_shape)
        )
        for h5_path in _dataset_h5_paths(dataloaders[split].dataset):
            with h5py.File(h5_path, "r") as h5_file:
                x_shape = tuple(h5_file["x"].shape)
                y_shape = tuple(h5_file["y"].shape)
                sample_count = int(h5_file["x"].shape[0])
                total_samples += sample_count

            print(
                "    %s | samples=%d | x_shape=%s | y_shape=%s | file=%s"
                % (
                    _path_to_data_id(data_dir, h5_path),
                    sample_count,
                    x_shape,
                    y_shape,
                    h5_path,
                )
            )
        print("    total samples=%d" % total_samples)


def save_run_args(args):
    args_yaml_path = os.path.join(args.run_dir, "args.yaml")
    save_args_yaml(
        args,
        args_yaml_path,
        exclude=[
            "run_dir",
            "pretrain_dir",
            "finetune_dir",
            "seq_len",
            "num_channels",
            "num_classes",
            "embed_dim",
            "heads",
            "depth",
        ],
    )
    print("Saved args: %s" % args_yaml_path)


def run(args):
    set_seed(args.seed)
    apply_model_config(args)
    device = select_device(args.device)

    pretrain_loaders = None
    pretrain_data_ids = []
    if args.stage in ["pretrain", "all"]:
        pretrain_loaders, pretrain_data_ids = build_dataloaders(
            args,
            device,
            args.pretrain_data_dir,
            args.pretrain_data_ids,
        )
        args.pretrain_data_ids = pretrain_data_ids
        _check_required_splits(pretrain_loaders, "Pretraining")

    finetune_loaders = None
    finetune_data_ids = []
    if args.stage in ["finetune", "all"]:
        finetune_loaders, finetune_data_ids = build_dataloaders(
            args,
            device,
            args.finetune_data_dir,
            args.finetune_data_ids,
        )
        args.finetune_data_ids = finetune_data_ids
        _check_required_splits(finetune_loaders, "Fine-tuning")
        _ensure_test_split(finetune_loaders, "Fine-tuning")

    make_run_dirs(args, pretrain_data_ids, finetune_data_ids)
    save_run_args(args)

    pretrained_path = args.pretrained_path
    if pretrain_loaders is not None:
        infer_data_shape(args, pretrain_loaders["train"])
        print_run_summary(
            args,
            "Pretraining",
            pretrain_loaders,
            device,
            args.pretrain_data_dir,
            pretrain_data_ids,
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

    if finetune_loaders is not None:
        infer_data_shape(args, finetune_loaders["train"])
        print_run_summary(
            args,
            "Fine-tuning",
            finetune_loaders,
            device,
            args.finetune_data_dir,
            finetune_data_ids,
        )
        print_dataset_summary(
            "Fine-tuning",
            args.finetune_data_dir,
            finetune_loaders,
        )
        train_finetuning(
            args,
            finetune_loaders["train"],
            finetune_loaders["val"],
            finetune_loaders.get("test"),
            device,
            pretrained_path=pretrained_path,
        )
