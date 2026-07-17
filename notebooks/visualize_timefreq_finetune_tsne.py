#!/usr/bin/env python3
"""Extract TimeFreq finetune features and draw t-SNE for selected data subsets.

Examples:
  python notebooks/visualize_timefreq_finetune_tsne.py --dataset PU --subset 1p
  python notebooks/visualize_timefreq_finetune_tsne.py --dataset PU --subset 5shot
  python notebooks/visualize_timefreq_finetune_tsne.py --dataset PU --subset test
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torch.utils.data import Subset


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from main import build_parser
from model.factory import build_model
from trainer.trainer import apply_model_config
from trainer.trainer import build_dataloaders
from trainer.trainer import configure_model_arch
from trainer.trainer import infer_data_shape
from utils.checkpoint import load_checkpoint
from utils.checkpoint import load_matching_weights


DEFAULT_RUN_DIR = "log/timefreq/timefreq_seed42_800bins"
DEFAULT_DATA_DIR_CANDIDATES = [
    "data/Process_data/Process_data",
    "/data1/PHMFD-data-prepocessing/Process_data",
    "/home/xyc3090/data1/PHMFD-data-prepocessing/Process_data",
    "/data1/hf_upload_PHMFD_data/Process_data/Finetune",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--dataset", default="PU")
    parser.add_argument(
        "--subset",
        choices=["1p", "5shot", "10shot", "test"],
        default="1p",
        help="Data subset to visualize. 1p/5shot/10shot use train_* files.",
    )
    parser.add_argument(
        "--data_dir",
        default="",
        help="Fine-tune data root. Defaults to a detected Process_data root.",
    )
    parser.add_argument(
        "--feature_branch",
        choices=["freq", "time", "joint"],
        default="joint",
    )
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--pca_components", type=int, default=50)
    parser.add_argument("--tsne_iterations", type=int, default=1000)
    parser.add_argument("--point_size", type=float, default=18.0)
    parser.add_argument("--alpha", type=float, default=0.78)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--output_dir",
        default="",
        help="Default: visualizations/timefreq_finetune_tsne/DATASET/SUBSET_BRANCH",
    )
    return parser.parse_args()


def resolve_data_dir(cli):
    if cli.data_dir:
        path = Path(cli.data_dir)
        if not path.exists():
            raise FileNotFoundError("data_dir not found: %s" % path)
        return str(path)
    for candidate in DEFAULT_DATA_DIR_CANDIDATES:
        path = Path(candidate)
        if (path / cli.dataset).is_dir():
            return str(path)
    raise FileNotFoundError(
        "Could not auto-detect data root for dataset %s. Pass --data_dir."
        % cli.dataset
    )


def resolve_checkpoint(cli):
    if cli.checkpoint:
        path = Path(cli.checkpoint)
    else:
        path = Path(cli.run_dir) / "finetune" / cli.dataset / "best_finetune.pt"
    if not path.exists():
        raise FileNotFoundError("checkpoint not found: %s" % path)
    return path


def subset_to_split_and_shot(subset):
    if subset == "test":
        return "test", 0
    if subset == "1p":
        return "train", 0
    if subset == "5shot":
        return "train", 5
    if subset == "10shot":
        return "train", 10
    raise ValueError("Unsupported subset: %s" % subset)


def restore_args(checkpoint, cli, data_dir):
    saved = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    args = build_parser().parse_args([])
    vars(args).update(saved)

    _, finetune_shot = subset_to_split_and_shot(cli.subset)
    args.model_arch = "timefreq"
    args.stage = "finetune"
    args.distributed = False
    args.device = cli.device
    args.augment_methods = []
    args.eval_batch_size = cli.batch_size
    args.finetune_batch_size = cli.batch_size
    args.num_workers = cli.num_workers
    args.parquet_num_workers = cli.num_workers
    args.limit_train_batches = 0
    args.limit_val_batches = 0
    args.limit_test_batches = 0
    args.finetune_data_dir = data_dir
    args.finetune_data_ids = [cli.dataset]
    args.finetune_shot = finetune_shot

    apply_model_config(args)
    configure_model_arch(args)
    return args


def select_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def move_batch(batch, device):
    moved = {}
    float_keys = {"time_x", "freq_x", "freq_tail_stats"}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif key in float_keys:
            moved[key] = value.float().to(device)
        else:
            moved[key] = value.to(device)
    labels = moved["y"]
    if labels.ndim > 1:
        labels = labels.argmax(dim=1)
    return moved, labels.long()


def extract_features(model, batch, branch):
    if branch == "freq":
        return model.frequency_features(batch)
    time_feature, freq_feature = model.branch_features(batch)
    if branch == "time":
        return time_feature
    return torch.cat([time_feature, freq_feature], dim=1)


def sampled_loader(loader, max_samples, seed, batch_size):
    dataset_size = len(loader.dataset)
    if max_samples <= 0 or dataset_size <= max_samples:
        return loader
    rng = np.random.RandomState(seed)
    indices = rng.choice(dataset_size, size=max_samples, replace=False).tolist()
    dataset = Subset(loader.dataset, indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        collate_fn=loader.collate_fn,
    )


def collect_features(model, loader, device, branch):
    features = []
    labels = []
    model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch, y = move_batch(raw_batch, device)
            feature = extract_features(model, batch, branch)
            features.append(feature.float().cpu().numpy())
            labels.append(y.cpu().numpy())
    if not features:
        raise RuntimeError("No samples found in selected subset")
    return np.concatenate(features), np.concatenate(labels)


def preprocess_features(features, pca_components, seed):
    features = StandardScaler().fit_transform(features)
    max_components = min(
        int(pca_components),
        int(features.shape[1]),
        int(features.shape[0] - 1),
    )
    if max_components >= 2 and features.shape[1] > max_components:
        features = PCA(
            n_components=max_components,
            random_state=seed,
        ).fit_transform(features)
    return features


def run_tsne(features, cli):
    if len(features) < 3:
        raise ValueError("t-SNE requires at least 3 samples")
    perplexity = min(float(cli.perplexity), max(1.0, (len(features) - 1) / 3.0))
    kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=cli.seed,
    )
    try:
        return TSNE(max_iter=int(cli.tsne_iterations), **kwargs).fit_transform(features)
    except TypeError:
        return TSNE(n_iter=int(cli.tsne_iterations), **kwargs).fit_transform(features)


def save_outputs(output_dir, features, labels, embedding, cli, checkpoint_path, data_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "features_tsne.npz",
        features=features,
        labels=labels,
        embedding=embedding,
        dataset=cli.dataset,
        subset=cli.subset,
        feature_branch=cli.feature_branch,
        checkpoint=str(checkpoint_path),
        data_dir=str(data_dir),
    )

    with (output_dir / "tsne.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "label", "tsne_1", "tsne_2"])
        for index, (point, label) in enumerate(zip(embedding, labels)):
            writer.writerow([index, int(label), float(point[0]), float(point[1])])

    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    bar_cmap = sns.cubehelix_palette(as_cmap=True)
    classes = np.asarray(sorted(np.unique(labels)))
    class_to_index = {int(class_id): idx for idx, class_id in enumerate(classes)}
    color_values = np.asarray([class_to_index[int(label)] for label in labels])

    fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=cli.dpi)
    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=color_values,
        cmap=bar_cmap,
        s=float(cli.point_size),
        alpha=float(cli.alpha),
        linewidths=0,
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, color="0.88", linewidth=0.45)
    sns.despine(fig=fig, ax=ax)
    if len(classes) <= 30:
        cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Class")
        cbar.set_ticks(np.arange(len(classes)))
        cbar.set_ticklabels([str(int(value)) for value in classes])
        cbar.ax.tick_params(width=0.6, length=2)
    fig.tight_layout(pad=0.2)
    fig.savefig(output_dir / "tsne.png", bbox_inches="tight", dpi=cli.dpi)
    plt.close(fig)


def main():
    cli = parse_args()
    checkpoint_path = resolve_checkpoint(cli)
    data_dir = resolve_data_dir(cli)
    split, _ = subset_to_split_and_shot(cli.subset)
    output_dir = (
        Path(cli.output_dir)
        if cli.output_dir
        else Path("visualizations")
        / "timefreq_finetune_tsne"
        / cli.dataset
        / ("%s_%s" % (cli.subset, cli.feature_branch))
    )

    device = select_device(cli.device)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    args = restore_args(checkpoint, cli, data_dir)
    loaders, _ = build_dataloaders(
        args,
        device,
        args.finetune_data_dir,
        args.finetune_data_ids,
        require_targets=True,
    )
    if split not in loaders:
        raise RuntimeError(
            "Split %s is unavailable. Check %s/%s for the requested subset."
            % (split, data_dir, cli.dataset)
        )
    reference_loader = loaders["train"] if "train" in loaders else loaders[split]
    infer_data_shape(args, reference_loader, infer_labels=True)
    model = build_model(args, num_classes=args.num_classes, for_pretraining=False)
    load_matching_weights(model, checkpoint_path, map_location="cpu")
    model.to(device)

    loader = sampled_loader(loaders[split], cli.max_samples, cli.seed, cli.batch_size)
    features, labels = collect_features(model, loader, device, cli.feature_branch)
    tsne_input = preprocess_features(features, cli.pca_components, cli.seed)
    embedding = run_tsne(tsne_input, cli)
    save_outputs(output_dir, features, labels, embedding, cli, checkpoint_path, data_dir)

    print("checkpoint: %s" % checkpoint_path)
    print("data_dir: %s" % data_dir)
    print("dataset/subset/split: %s/%s/%s" % (cli.dataset, cli.subset, split))
    print("features: %s labels: %s" % (features.shape, sorted(np.unique(labels).tolist())))
    print("saved: %s" % output_dir)


if __name__ == "__main__":
    main()
