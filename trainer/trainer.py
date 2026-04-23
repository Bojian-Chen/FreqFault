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
from utils.seed import set_seed


MODEL_CONFIGS = {
    "tiny": {"embed_dim": 128, "heads": 4, "depth": 4},
    "small": {"embed_dim": 256, "heads": 8, "depth": 8},
    "base": {"embed_dim": 512, "heads": 12, "depth": 16},
}
# config_map = {
#     'tiny': {'embed_dim': 128, 'heads': 4, 'depth': 4, 'project_head_dim': 16},
#     'small': {'embed_dim': 256, 'heads': 8, 'depth': 8, 'project_head_dim': 32},
#     'base': {'embed_dim': 512, 'heads': 12, 'depth': 16, 'project_head_dim': 16},
# }

def apply_model_config(args):
    config = MODEL_CONFIGS[args.model_size]
    for key, value in config.items():
        setattr(args, key, value)


def select_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _find_split_paths(data_dir, file_name):
    if not file_name:
        return []

    if isinstance(data_dir, (list, tuple)):
        data_dirs = data_dir
    else:
        data_dirs = [data_dir]

    paths = []
    for one_data_dir in data_dirs:
        h5_path = os.path.join(one_data_dir, file_name)
        if os.path.isfile(h5_path):
            paths.append(h5_path)
    return paths


def build_dataloaders(args, device):
    split_files = {
        "train": args.train_file,
        "val": args.val_file,
        "test": args.test_file,
    }

    dataloaders = {}
    for split, file_name in split_files.items():
        h5_paths = _find_split_paths(args.data_dir, file_name)
        if len(h5_paths) == 0:
            continue

        transform = build_transform(
            normalize_per_sample=args.normalize_per_sample,
            augment=(split == "train" and args.augment),
            jitter_std=args.jitter_std,
            scale_std=args.scale_std,
            shift_ratio=args.shift_ratio,
            augment_probability=args.augment_probability,
        )

        dataloaders[split] = build_h5_dataloader(
            h5_paths,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            strict_keys=False,
            transform=transform,
        )

    if len(dataloaders) == 0:
        raise IOError("No h5 files found in: %s" % args.data_dir)
    return dataloaders


def _dataset_h5_paths(dataset):
    if isinstance(dataset, MultiH5Dataset):
        return dataset.h5_paths
    return [dataset.h5_path]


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


def make_run_dirs(args):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = "%s_%s_%s" % (args.stage, args.model_size, timestamp)
    args.run_dir = os.path.join(args.output_dir, run_name)
    args.pretrain_dir = os.path.join(args.run_dir, "pretrain")
    args.finetune_dir = os.path.join(args.run_dir, "finetune")
    os.makedirs(args.pretrain_dir, exist_ok=True)
    os.makedirs(args.finetune_dir, exist_ok=True)


def print_run_summary(args, dataloaders, device):
    print("Device: %s" % device)
    print("Data dir: %s" % args.data_dir)
    print("Splits: %s" % ", ".join(sorted(dataloaders.keys())))
    print(
        "Input: channels=%d seq_len=%d patch_size=%d num_classes=%d"
        % (args.num_channels, args.seq_len, args.patch_size, args.num_classes)
    )
    print(
        "Model: %s embed_dim=%d heads=%d depth=%d"
        % (args.model_size, args.embed_dim, args.heads, args.depth)
    )
    print(
        "Data transform: normalize_per_sample=%s train_augment=%s"
        % (args.normalize_per_sample, args.augment)
    )
    print("Output: %s" % args.run_dir)


def run(args):
    set_seed(args.seed)
    apply_model_config(args)
    device = select_device(args.device)

    dataloaders = build_dataloaders(args, device)
    if "train" not in dataloaders:
        raise ValueError("A train split is required")
    if "val" not in dataloaders:
        raise ValueError("A val split is required")
    if "test" not in dataloaders:
        print("No test split found; validation split will also be used for testing.")
        dataloaders["test"] = dataloaders["val"]

    infer_data_shape(args, dataloaders["train"])
    make_run_dirs(args)
    print_run_summary(args, dataloaders, device)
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

    pretrained_path = args.pretrained_path
    if args.stage in ["pretrain", "all"]:
        result = train_pretraining(
            args,
            dataloaders["train"],
            dataloaders.get("val"),
            device,
        )
        pretrained_path = result["best_path"] or pretrained_path

    if args.stage in ["finetune", "all"]:
        train_finetuning(
            args,
            dataloaders["train"],
            dataloaders["val"],
            dataloaders.get("test"),
            device,
            pretrained_path=pretrained_path,
        )
