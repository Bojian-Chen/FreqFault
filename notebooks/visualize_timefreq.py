#!/usr/bin/env python3
"""Visualize timefreq embeddings and frequency-branch attribution.

Quick example:
  python notebooks/visualize_timefreq.py \
    --checkpoint log/timefreq/RUN/finetune/PU/best_finetune.pt \
    --dataset PU \
    --methods tsne \
    --saliency_samples 256 \
    --attention_samples 32 \
    --attention_classes 0 1 2

Attribution outputs:
  Gradient x Input:
    Answers which FFT bins affect a frequency-only class score.
    Files: key_frequency_global.png, key_frequency_by_class.png,
    key_frequencies_topk.csv, key_frequency_importance.npz.

  Gradient-weighted Attention Rollout:
    Answers which frequency-to-frequency attention paths support a class score.
    Files: attention_rollout_global.png, attention_rollout_by_class.png,
    attention_relation_global.png, attention_relation_class_<ID>.png,
    attention_rollout_topk.csv, attention_rollout.npz.

Attention rollout requires ``global_fft`` and ``harmonic_pope``. UMAP requires
the optional ``umap-learn`` package.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
from model.time_frequency_common import HarmonicPoPEEncoder
from trainer.trainer import apply_model_config
from trainer.trainer import build_dataloaders
from trainer.trainer import configure_model_arch
from trainer.trainer import infer_data_shape
from utils.checkpoint import load_checkpoint
from utils.checkpoint import load_matching_weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dataset",
        default="",
        help="Dataset folder name. Defaults to the checkpoint's only finetune dataset.",
    )
    parser.add_argument(
        "--data_dir",
        default="",
        help="Override finetune_data_dir saved in the checkpoint.",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--feature_branch",
        choices=["freq", "time", "joint"],
        default="freq",
        help="Backbone feature used for t-SNE/UMAP.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["tsne", "umap"],
        default=["tsne", "umap"],
    )
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--umap_neighbors", type=int, default=15)
    parser.add_argument("--umap_min_dist", type=float, default=0.1)
    parser.add_argument(
        "--saliency_samples",
        type=int,
        default=256,
        help="Number of samples for key-frequency attribution; 0 disables it.",
    )
    parser.add_argument(
        "--saliency_target",
        choices=["true", "predicted", "feature_norm"],
        default="true",
        help=(
            "Gradient x Input target: true class, predicted class, or the "
            "frequency feature norm."
        ),
    )
    parser.add_argument(
        "--attention_samples",
        type=int,
        default=32,
        help=(
            "Samples for gradient-weighted attention rollout; 0 disables it. "
            "Keep this smaller than --saliency_samples because the full "
            "attention graph is retained."
        ),
    )
    parser.add_argument(
        "--attention_batch_size",
        type=int,
        default=2,
        help="Small batch size used for attention rollout.",
    )
    parser.add_argument(
        "--attention_target",
        choices=["true", "predicted"],
        default="true",
        help="Class score used to weight attention gradients.",
    )
    parser.add_argument(
        "--attention_classes",
        nargs="*",
        type=int,
        default=[],
        help=(
            "Class IDs for which full F x F relation heatmaps are saved. "
            "The one-dimensional per-class frequency map is always saved "
            "for every observed class."
        ),
    )
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument(
        "--output_dir",
        default="",
        help="Default: CHECKPOINT_DIR/visualizations/SPLIT.",
    )
    return parser.parse_args()


def _restore_args(checkpoint, cli):
    saved = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    args = build_parser().parse_args([])
    vars(args).update(saved)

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
    if cli.data_dir:
        args.finetune_data_dir = cli.data_dir

    dataset = cli.dataset
    if not dataset:
        saved_ids = list(getattr(args, "finetune_data_ids", []) or [])
        if len(saved_ids) != 1:
            raise ValueError(
                "--dataset is required when the checkpoint does not contain "
                "exactly one finetune dataset"
            )
        dataset = saved_ids[0]
    args.finetune_data_ids = [dataset]

    apply_model_config(args)
    configure_model_arch(args)
    return args, dataset


def _select_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _move_batch(batch, device):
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


def _extract_features(model, batch, branch):
    if branch == "freq":
        return model.frequency_features(batch)
    time_feature, freq_feature = model.branch_features(batch)
    if branch == "time":
        return time_feature
    return torch.cat([time_feature, freq_feature], dim=1)


def sampled_loader(loader, max_samples, seed, batch_size=None):
    dataset_size = len(loader.dataset)
    effective_batch_size = batch_size or loader.batch_size
    if (
        (max_samples <= 0 or dataset_size <= max_samples)
        and effective_batch_size == loader.batch_size
    ):
        return loader
    dataset = loader.dataset
    if max_samples > 0 and dataset_size > max_samples:
        rng = np.random.RandomState(seed)
        indices = rng.choice(dataset_size, size=max_samples, replace=False).tolist()
        dataset = Subset(loader.dataset, indices)
    return DataLoader(
        dataset,
        batch_size=effective_batch_size,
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
        for batch in loader:
            batch, y = _move_batch(batch, device)
            feature = _extract_features(model, batch, branch)
            features.append(feature.float().cpu().numpy())
            labels.append(y.cpu().numpy())
    if not features:
        raise RuntimeError("No samples found in the selected split")
    return np.concatenate(features), np.concatenate(labels)


def stratified_subsample(features, labels, max_samples, seed):
    if max_samples <= 0 or len(labels) <= max_samples:
        return features, labels
    rng = np.random.RandomState(seed)
    selected = []
    classes = np.unique(labels)
    quota = max(1, max_samples // len(classes))
    for class_id in classes:
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        selected.extend(indices[:quota].tolist())
    if len(selected) < max_samples:
        remaining = np.setdiff1d(
            np.arange(len(labels)),
            np.asarray(selected, dtype=np.int64),
            assume_unique=False,
        )
        rng.shuffle(remaining)
        selected.extend(remaining[: max_samples - len(selected)].tolist())
    selected = np.asarray(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected)
    return features[selected], labels[selected]


def _preprocess_features(features, seed):
    scaled = StandardScaler().fit_transform(features)
    max_components = min(50, scaled.shape[1], scaled.shape[0] - 1)
    if max_components >= 2 and scaled.shape[1] > max_components:
        scaled = PCA(
            n_components=max_components,
            random_state=seed,
        ).fit_transform(scaled)
    return scaled


def compute_embedding(method, features, cli):
    if len(features) < 3:
        raise ValueError("At least 3 samples are required for embedding")
    if method == "tsne":
        perplexity = min(float(cli.perplexity), max(1.0, (len(features) - 1) / 3.0))
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=cli.seed,
        ).fit_transform(features)

    try:
        import umap
    except ImportError:
        print("Skip UMAP: install the optional dependency with `pip install umap-learn`.")
        return None
    neighbors = min(max(2, cli.umap_neighbors), len(features) - 1)
    return umap.UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=cli.umap_min_dist,
        metric="euclidean",
        random_state=cli.seed,
    ).fit_transform(features)


def save_embedding(output_dir, method, embedding, labels, branch):
    csv_path = output_dir / ("%s_%s.csv" % (branch, method))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "label", "x", "y"])
        for index, (point, label) in enumerate(zip(embedding, labels)):
            writer.writerow([index, int(label), float(point[0]), float(point[1])])

    fig, ax = plt.subplots(figsize=(9, 7))
    classes = np.unique(labels)
    cmap = plt.get_cmap("tab20", max(1, len(classes)))
    for color_id, class_id in enumerate(classes):
        mask = labels == class_id
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=18,
            alpha=0.75,
            color=cmap(color_id),
            label=str(int(class_id)),
            linewidths=0,
        )
    ax.set_title("%s of timefreq %s features" % (method.upper(), branch))
    ax.set_xlabel("%s-1" % method.upper())
    ax.set_ylabel("%s-2" % method.upper())
    ax.grid(alpha=0.15)
    if len(classes) <= 30:
        ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / ("%s_%s.png" % (branch, method)), dpi=220)
    plt.close(fig)


def _frequency_only_scores(model, freq_feature, labels, target_mode):
    if target_mode == "feature_norm":
        return freq_feature.square().sum(dim=1).sqrt(), labels
    if model.head is None:
        raise ValueError(
            "true/predicted saliency requires a fine-tuned checkpoint with a classifier"
        )
    time_zeros = torch.zeros_like(freq_feature)
    logits = model.predict(torch.cat([time_zeros, freq_feature], dim=1))
    targets = labels if target_mode == "true" else logits.argmax(dim=1)
    scores = logits.gather(1, targets.view(-1, 1)).squeeze(1)
    return scores, targets


def collect_frequency_saliency(model, loader, device, cli):
    if model.use_model_fft:
        raise ValueError(
            "Key-frequency attribution currently requires freq_tokenizer=global_fft"
        )

    class_sums = {}
    class_counts = {}
    global_sum = None
    global_count = None
    processed = 0
    model.eval()

    for raw_batch in loader:
        if processed >= cli.saliency_samples:
            break
        batch, labels = _move_batch(raw_batch, device)
        remaining = cli.saliency_samples - processed
        if labels.size(0) > remaining:
            for key, value in list(batch.items()):
                if torch.is_tensor(value) and value.ndim > 0:
                    batch[key] = value[:remaining]
            labels = labels[:remaining]

        freq_x = batch["freq_x"].detach().clone().requires_grad_(True)
        batch["freq_x"] = freq_x
        model.zero_grad(set_to_none=True)
        freq_feature = model.frequency_features(batch)
        scores, attribution_labels = _frequency_only_scores(
            model,
            freq_feature,
            labels,
            cli.saliency_target,
        )
        gradients = torch.autograd.grad(scores.sum(), freq_x)[0]
        importance = (gradients * freq_x).abs().mean(dim=1)
        valid = batch["freq_mask"].to(dtype=importance.dtype)
        importance = importance * valid

        batch_sum = importance.detach().cpu().double()
        batch_valid = valid.detach().cpu().double()
        if global_sum is None:
            global_sum = torch.zeros(batch_sum.size(1), dtype=torch.float64)
            global_count = torch.zeros(batch_sum.size(1), dtype=torch.float64)
        global_sum += batch_sum.sum(dim=0)
        global_count += batch_valid.sum(dim=0)

        labels_cpu = attribution_labels.detach().cpu()
        for class_id in labels_cpu.unique().tolist():
            mask = labels_cpu == class_id
            if class_id not in class_sums:
                class_sums[class_id] = torch.zeros_like(global_sum)
                class_counts[class_id] = torch.zeros_like(global_count)
            class_sums[class_id] += batch_sum[mask].sum(dim=0)
            class_counts[class_id] += batch_valid[mask].sum(dim=0)
        processed += labels.size(0)

    if processed == 0:
        raise RuntimeError("No samples were processed for frequency attribution")

    eps = torch.finfo(torch.float64).eps
    global_mean = (global_sum / global_count.clamp_min(1.0)).numpy()
    classes = sorted(class_sums)
    class_mean = np.stack(
        [
            (class_sums[class_id] / class_counts[class_id].clamp_min(1.0)).numpy()
            for class_id in classes
        ]
    )
    global_mean /= max(float(global_mean.max()), eps)
    row_max = np.maximum(class_mean.max(axis=1, keepdims=True), eps)
    class_mean = class_mean / row_max
    return global_mean, class_mean, np.asarray(classes), processed


def _gradient_weighted_rollout(attentions, gradients, token_mask):
    if len(attentions) != len(gradients):
        raise ValueError("Attention and gradient layer counts do not match")
    num_samples, _, num_tokens, _ = attentions[0].shape
    dtype = attentions[0].dtype
    device = attentions[0].device
    identity = torch.eye(num_tokens, device=device, dtype=dtype).unsqueeze(0)
    rollout = identity.expand(num_samples, -1, -1)

    valid = token_mask.to(device=device, dtype=torch.bool)
    relation_mask = valid.unsqueeze(1) & valid.unsqueeze(2)
    valid_float = valid.to(dtype=dtype)
    valid_identity = identity * valid_float.unsqueeze(-1)

    for attention, gradient in zip(attentions, gradients):
        weighted = torch.relu(attention * gradient).mean(dim=1)
        weighted = weighted * relation_mask.to(dtype=dtype)
        weighted_sum = weighted.sum(dim=-1, keepdim=True)
        normalized = weighted / weighted_sum.clamp_min(1e-12)
        transition = 0.5 * normalized + 0.5 * valid_identity
        no_signal = weighted_sum <= 1e-12
        transition = torch.where(no_signal, valid_identity, transition)
        rollout = torch.bmm(transition, rollout)
        rollout = rollout * relation_mask.to(dtype=dtype)

    query_weights = valid_float / valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    importance = (rollout * query_weights.unsqueeze(-1)).sum(dim=1)
    importance = importance * valid_float
    return rollout, importance


def collect_attention_rollout(model, loader, device, cli):
    if model.use_model_fft:
        raise ValueError(
            "Attention rollout requires freq_tokenizer=global_fft"
        )
    if not isinstance(model.freq_encoder, HarmonicPoPEEncoder):
        raise ValueError(
            "Attention rollout requires freq_position_encoding=harmonic_pope"
        )

    global_importance_sum = None
    global_relation_sum = None
    global_count = 0
    class_importance_sums = {}
    class_relation_sums = {}
    class_counts = {}
    requested_relations = set(cli.attention_classes)
    processed = 0
    model.eval()

    for raw_batch in loader:
        if processed >= cli.attention_samples:
            break
        batch, labels = _move_batch(raw_batch, device)
        remaining = cli.attention_samples - processed
        if labels.size(0) > remaining:
            for key, value in list(batch.items()):
                if torch.is_tensor(value) and value.ndim > 0:
                    batch[key] = value[:remaining]
            labels = labels[:remaining]

        model.zero_grad(set_to_none=True)
        (
            freq_feature,
            attentions,
            token_mask,
            batch_size,
            num_channels,
        ) = model.frequency_features_with_attentions(batch)
        scores, attribution_labels = _frequency_only_scores(
            model,
            freq_feature,
            labels,
            cli.attention_target,
        )
        gradients = torch.autograd.grad(scores.sum(), attentions)
        rollout, importance = _gradient_weighted_rollout(
            attentions,
            gradients,
            token_mask,
        )

        num_tokens = rollout.size(-1)
        rollout = rollout.view(
            batch_size,
            num_channels,
            num_tokens,
            num_tokens,
        ).mean(dim=1)
        importance = importance.view(
            batch_size,
            num_channels,
            num_tokens,
        ).mean(dim=1)
        rollout_cpu = rollout.detach().cpu().double()
        importance_cpu = importance.detach().cpu().double()
        labels_cpu = attribution_labels.detach().cpu()

        if global_importance_sum is None:
            global_importance_sum = torch.zeros(num_tokens, dtype=torch.float64)
            global_relation_sum = torch.zeros(
                num_tokens,
                num_tokens,
                dtype=torch.float64,
            )
        global_importance_sum += importance_cpu.sum(dim=0)
        global_relation_sum += rollout_cpu.sum(dim=0)
        global_count += batch_size

        for class_id in labels_cpu.unique().tolist():
            mask = labels_cpu == class_id
            class_count = int(mask.sum())
            if class_id not in class_importance_sums:
                class_importance_sums[class_id] = torch.zeros_like(
                    global_importance_sum
                )
                class_counts[class_id] = 0
            class_importance_sums[class_id] += importance_cpu[mask].sum(dim=0)
            class_counts[class_id] += class_count
            if class_id in requested_relations:
                if class_id not in class_relation_sums:
                    class_relation_sums[class_id] = torch.zeros_like(
                        global_relation_sum
                    )
                class_relation_sums[class_id] += rollout_cpu[mask].sum(dim=0)
        processed += batch_size

    if processed == 0:
        raise RuntimeError("No samples were processed for attention rollout")

    eps = torch.finfo(torch.float64).eps
    global_importance = (global_importance_sum / global_count).numpy()
    global_relation = (global_relation_sum / global_count).numpy()
    classes = sorted(class_importance_sums)
    class_importance = np.stack(
        [
            (class_importance_sums[class_id] / class_counts[class_id]).numpy()
            for class_id in classes
        ]
    )
    class_relations = {
        class_id: (
            class_relation_sums[class_id] / class_counts[class_id]
        ).numpy()
        for class_id in sorted(class_relation_sums)
    }

    np.fill_diagonal(global_relation, 0.0)
    for relation in class_relations.values():
        np.fill_diagonal(relation, 0.0)
    global_importance /= max(float(global_importance.max()), eps)
    class_importance /= np.maximum(
        class_importance.max(axis=1, keepdims=True),
        eps,
    )
    global_relation /= max(float(global_relation.max()), eps)
    for class_id, relation in class_relations.items():
        relation /= max(float(relation.max()), eps)
        class_relations[class_id] = relation
    return (
        global_importance,
        class_importance,
        np.asarray(classes),
        global_relation,
        class_relations,
        processed,
    )


def save_frequency_saliency(
    output_dir,
    global_importance,
    class_importance,
    classes,
    window_seconds,
    top_k,
    target_mode,
):
    frequencies = np.arange(1, len(global_importance) + 1) / float(window_seconds)
    top_k = min(max(1, top_k), len(frequencies))
    global_top = np.argsort(global_importance)[-top_k:][::-1]

    with (output_dir / "key_frequencies_topk.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "class", "rank", "bin", "frequency_hz", "importance"])
        for rank, index in enumerate(global_top, start=1):
            writer.writerow(
                ["global", "", rank, index + 1, frequencies[index], global_importance[index]]
            )
        for row, class_id in enumerate(classes):
            indices = np.argsort(class_importance[row])[-top_k:][::-1]
            for rank, index in enumerate(indices, start=1):
                writer.writerow(
                    [
                        "class",
                        int(class_id),
                        rank,
                        index + 1,
                        frequencies[index],
                        class_importance[row, index],
                    ]
                )

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frequencies, global_importance, linewidth=1.3)
    ax.scatter(
        frequencies[global_top],
        global_importance[global_top],
        s=25,
        color="crimson",
        zorder=3,
    )
    for index in global_top[: min(5, top_k)]:
        ax.annotate(
            "%.1f Hz" % frequencies[index],
            (frequencies[index], global_importance[index]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_title("Frequency-only importance (%s target)" % target_mode)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized |gradient x input|")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "key_frequency_global.png", dpi=220)
    plt.close(fig)

    fig_height = max(3.5, 0.35 * len(classes) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    image = ax.imshow(
        class_importance,
        aspect="auto",
        origin="lower",
        extent=[frequencies[0], frequencies[-1], -0.5, len(classes) - 0.5],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels([str(int(class_id)) for class_id in classes])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Class")
    ax.set_title("Per-class key-frequency map (%s target)" % target_mode)
    fig.colorbar(image, ax=ax, label="Class-normalized importance")
    fig.tight_layout()
    fig.savefig(output_dir / "key_frequency_by_class.png", dpi=220)
    plt.close(fig)

    np.savez_compressed(
        output_dir / "key_frequency_importance.npz",
        frequencies_hz=frequencies,
        global_importance=global_importance,
        class_importance=class_importance,
        classes=classes,
    )


def _save_relation_heatmap(path, relation, frequencies, title):
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(
        relation,
        origin="lower",
        aspect="auto",
        extent=[
            frequencies[0],
            frequencies[-1],
            frequencies[0],
            frequencies[-1],
        ],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_xlabel("Key/source frequency (Hz)")
    ax.set_ylabel("Query/destination frequency (Hz)")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Normalized rollout contribution")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_attention_rollout(
    output_dir,
    global_importance,
    class_importance,
    classes,
    global_relation,
    class_relations,
    window_seconds,
    top_k,
    target_mode,
):
    frequencies = np.arange(1, len(global_importance) + 1) / float(window_seconds)
    top_k = min(max(1, top_k), len(frequencies))
    global_top = np.argsort(global_importance)[-top_k:][::-1]

    with (output_dir / "attention_rollout_topk.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "class", "rank", "bin", "frequency_hz", "importance"])
        for rank, index in enumerate(global_top, start=1):
            writer.writerow(
                ["global", "", rank, index + 1, frequencies[index], global_importance[index]]
            )
        for row, class_id in enumerate(classes):
            indices = np.argsort(class_importance[row])[-top_k:][::-1]
            for rank, index in enumerate(indices, start=1):
                writer.writerow(
                    [
                        "class",
                        int(class_id),
                        rank,
                        index + 1,
                        frequencies[index],
                        class_importance[row, index],
                    ]
                )

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frequencies, global_importance, linewidth=1.3)
    ax.scatter(
        frequencies[global_top],
        global_importance[global_top],
        s=25,
        color="crimson",
        zorder=3,
    )
    for index in global_top[: min(5, top_k)]:
        ax.annotate(
            "%.1f Hz" % frequencies[index],
            (frequencies[index], global_importance[index]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_title(
        "Gradient-weighted attention rollout (%s target)" % target_mode
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized rollout importance")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "attention_rollout_global.png", dpi=220)
    plt.close(fig)

    fig_height = max(3.5, 0.35 * len(classes) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    image = ax.imshow(
        class_importance,
        aspect="auto",
        origin="lower",
        extent=[frequencies[0], frequencies[-1], -0.5, len(classes) - 0.5],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels([str(int(class_id)) for class_id in classes])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Class")
    ax.set_title(
        "Per-class gradient-weighted attention rollout (%s target)"
        % target_mode
    )
    fig.colorbar(image, ax=ax, label="Class-normalized rollout importance")
    fig.tight_layout()
    fig.savefig(output_dir / "attention_rollout_by_class.png", dpi=220)
    plt.close(fig)

    _save_relation_heatmap(
        output_dir / "attention_relation_global.png",
        global_relation,
        frequencies,
        "Global gradient-weighted frequency relation",
    )
    for class_id, relation in class_relations.items():
        _save_relation_heatmap(
            output_dir / ("attention_relation_class_%d.png" % class_id),
            relation,
            frequencies,
            "Class %d gradient-weighted frequency relation" % class_id,
        )

    relation_classes = np.asarray(sorted(class_relations), dtype=np.int64)
    if len(relation_classes) > 0:
        relation_values = np.stack(
            [class_relations[class_id] for class_id in relation_classes]
        )
    else:
        relation_values = np.empty(
            (0, len(frequencies), len(frequencies)),
            dtype=np.float64,
        )
    np.savez_compressed(
        output_dir / "attention_rollout.npz",
        frequencies_hz=frequencies,
        global_importance=global_importance,
        class_importance=class_importance,
        classes=classes,
        global_relation=global_relation,
        relation_classes=relation_classes,
        class_relations=relation_values,
    )


def main():
    cli = parse_args()
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)

    checkpoint_path = Path(cli.checkpoint).expanduser().resolve()
    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    args, dataset = _restore_args(checkpoint, cli)
    device = _select_device(cli.device)

    loaders, _ = build_dataloaders(
        args,
        device,
        args.finetune_data_dir,
        [dataset],
        require_targets=True,
    )
    if cli.split not in loaders:
        raise ValueError(
            "Split %s is unavailable; found: %s"
            % (cli.split, ", ".join(sorted(loaders)))
        )
    shape_loader = loaders.get("train", loaders[cli.split])
    infer_data_shape(args, shape_loader, infer_labels=True)

    model = build_model(args).to(device)
    load_matching_weights(model, str(checkpoint_path), map_location=device)
    model.eval()

    output_dir = (
        Path(cli.output_dir).expanduser()
        if cli.output_dir
        else checkpoint_path.parent / "visualizations" / cli.split
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_loader = sampled_loader(
        loaders[cli.split],
        cli.max_samples,
        cli.seed,
    )
    features, labels = collect_features(
        model,
        feature_loader,
        device,
        cli.feature_branch,
    )
    features, labels = stratified_subsample(
        features,
        labels,
        cli.max_samples,
        cli.seed,
    )
    np.savez_compressed(
        output_dir / ("%s_features.npz" % cli.feature_branch),
        features=features,
        labels=labels,
    )
    reduced_features = _preprocess_features(features, cli.seed)
    for method in cli.methods:
        embedding = compute_embedding(method, reduced_features, cli)
        if embedding is not None:
            save_embedding(
                output_dir,
                method,
                embedding,
                labels,
                cli.feature_branch,
            )

    if cli.saliency_samples > 0:
        saliency_loader = sampled_loader(
            loaders[cli.split],
            cli.saliency_samples,
            cli.seed + 1,
        )
        global_importance, class_importance, classes, processed = (
            collect_frequency_saliency(
                model,
                saliency_loader,
                device,
                cli,
            )
        )
        save_frequency_saliency(
            output_dir,
            global_importance,
            class_importance,
            classes,
            args.window_seconds,
            cli.top_k,
            cli.saliency_target,
        )
        print("Frequency attribution samples: %d" % processed)

    if cli.attention_samples > 0:
        attention_loader = sampled_loader(
            loaders[cli.split],
            cli.attention_samples,
            cli.seed + 2,
            batch_size=cli.attention_batch_size,
        )
        (
            global_importance,
            class_importance,
            classes,
            global_relation,
            class_relations,
            processed,
        ) = collect_attention_rollout(
            model,
            attention_loader,
            device,
            cli,
        )
        save_attention_rollout(
            output_dir,
            global_importance,
            class_importance,
            classes,
            global_relation,
            class_relations,
            args.window_seconds,
            cli.top_k,
            cli.attention_target,
        )
        print("Attention rollout samples: %d" % processed)

    print("Saved visualizations to %s" % output_dir)


if __name__ == "__main__":
    main()
