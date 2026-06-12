#!/usr/bin/env python3
"""Compare PU train_1p raw-data preprocessing with 3x3 t-SNE panels.

No model or checkpoint is used. Each panel applies one input-length treatment
and one representation directly to the same labeled PU train_1p samples.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.manifold import trustworthiness
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA_PATH = (
    "/home/xyc3090/data1/PHMFD-data-prepocessing/"
    "Process_data/PU/train_1p.parquet"
)

LENGTH_MODES = [
    ("raw01", "Full 0.1 s (6400 points)"),
    ("resample1024", "Full 0.1 s resampled to 1024"),
    ("truncate1024", "First 1024 points (0.016 s)"),
]

REPRESENTATIONS = [
    ("time", "Time"),
    ("global_fft", "Global FFT"),
    ("patch_fft", "Patch then FFT"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--output_dir",
        default="visualizations/pu_1p_raw_tsne",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Maximum stratified samples; 0 uses all PU train_1p samples.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--pca_components", type=int, default=50)
    parser.add_argument("--tsne_iterations", type=int, default=1000)
    parser.add_argument(
        "--score_neighbors",
        type=int,
        default=10,
        help="Neighborhood size for trustworthiness and label purity scores.",
    )
    parser.add_argument("--freq_max_bins", type=int, default=800)
    parser.add_argument("--num_time_patches", type=int, default=16)
    parser.add_argument("--patch_fft_bins", type=int, default=32)
    parser.add_argument(
        "--patch_fft_window",
        choices=["rect", "hann"],
        default="hann",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def _channel_first(sample):
    array = np.asarray(sample, dtype=np.float32)
    if array.ndim == 1:
        return array[None, :]
    if array.ndim != 2:
        raise ValueError("Expected [L], [C,L], or [L,C], got %s" % (array.shape,))
    if array.shape[0] >= array.shape[1]:
        return array.T.copy()
    return array.copy()


def load_parquet(path):
    table = pq.read_table(path, columns=["samples", "labels"])
    samples = [_channel_first(value.as_py()) for value in table["samples"]]
    shapes = {tuple(sample.shape) for sample in samples}
    if len(shapes) != 1:
        raise ValueError("PU train_1p contains mixed sample shapes: %s" % sorted(shapes))
    labels = np.asarray(table["labels"].to_numpy(), dtype=np.int64)
    return torch.from_numpy(np.stack(samples)), labels


def stratified_indices(labels, max_samples, seed):
    sample_count = len(labels)
    if max_samples <= 0 or max_samples >= sample_count:
        return np.arange(sample_count, dtype=np.int64)
    class_count = len(np.unique(labels))
    if max_samples < class_count:
        raise ValueError(
            "max_samples (%d) must be at least the number of classes (%d)"
            % (max_samples, class_count)
        )
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=max_samples,
        random_state=seed,
    )
    indices, _ = next(splitter.split(np.zeros(sample_count), labels))
    return np.sort(indices.astype(np.int64))


def sample_zscore(x):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / std.clamp_min(1e-8)


def apply_length_mode(x, mode):
    if mode == "raw01":
        return x
    if mode == "resample1024":
        return F.interpolate(
            x,
            size=1024,
            mode="linear",
            align_corners=False,
        )
    if mode == "truncate1024":
        if x.shape[-1] < 1024:
            raise ValueError("Cannot truncate length %d to 1024" % x.shape[-1])
        return x[..., :1024].contiguous()
    raise ValueError("Unsupported length mode: %s" % mode)


def global_fft(x, max_bins):
    length = int(x.shape[-1])
    magnitude = torch.fft.rfft(x.float(), dim=-1).abs() / float(length)
    magnitude = magnitude[..., 1:1 + max_bins]
    if magnitude.shape[-1] < max_bins:
        magnitude = F.pad(magnitude, (0, max_bins - magnitude.shape[-1]))
    return magnitude


def patch_fft(x, num_patches, bins_per_patch, window_name):
    seq_len = int(x.shape[-1])
    outputs = []
    for patch_id in range(num_patches):
        start = (patch_id * seq_len) // num_patches
        end = ((patch_id + 1) * seq_len) // num_patches
        patch = x[..., start:end].float()
        patch_len = int(patch.shape[-1])
        if patch_len < 2:
            magnitude = x.new_zeros(*x.shape[:-1], 0)
        else:
            if window_name == "hann":
                window = torch.hann_window(
                    patch_len,
                    periodic=True,
                    dtype=patch.dtype,
                    device=patch.device,
                )
                patch = patch * window
            magnitude = torch.fft.rfft(patch, dim=-1).abs()
            magnitude = magnitude[..., 1:1 + bins_per_patch] / float(patch_len)
        if magnitude.shape[-1] < bins_per_patch:
            magnitude = F.pad(
                magnitude,
                (0, bins_per_patch - magnitude.shape[-1]),
            )
        outputs.append(magnitude)
    return torch.cat(outputs, dim=-1)


def make_representation(x, representation, args):
    normalized = sample_zscore(x)
    if representation == "time":
        values = normalized
    elif representation == "global_fft":
        values = global_fft(normalized, args.freq_max_bins)
    elif representation == "patch_fft":
        values = patch_fft(
            normalized,
            args.num_time_patches,
            args.patch_fft_bins,
            args.patch_fft_window,
        )
    else:
        raise ValueError("Unsupported representation: %s" % representation)
    return values.flatten(start_dim=1).cpu().numpy()


def preprocess_for_tsne(features, args):
    features = StandardScaler().fit_transform(features)
    max_components = min(
        int(args.pca_components),
        int(features.shape[1]),
        int(features.shape[0] - 1),
    )
    if max_components >= 2 and features.shape[1] > max_components:
        features = PCA(
            n_components=max_components,
            random_state=args.seed,
        ).fit_transform(features)
    return features


def run_tsne(features, args):
    if features.shape[0] < 3:
        raise ValueError("t-SNE requires at least 3 samples")
    perplexity = min(
        float(args.perplexity),
        max(1.0, (features.shape[0] - 1) / 3.0),
    )
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        n_iter=int(args.tsne_iterations),
        random_state=args.seed,
    ).fit_transform(features)


def compute_scores(tsne_input, embedding, labels, args):
    max_neighbors = max(1, (len(labels) - 1) // 2)
    neighbors = min(max(1, int(args.score_neighbors)), max_neighbors)
    nearest = NearestNeighbors(n_neighbors=neighbors + 1)
    nearest.fit(embedding)
    neighbor_indices = nearest.kneighbors(
        embedding,
        return_distance=False,
    )[:, 1:]
    label_purity = np.mean(labels[neighbor_indices] == labels[:, None])
    return {
        "pca_silhouette": float(silhouette_score(tsne_input, labels)),
        "tsne_silhouette": float(silhouette_score(embedding, labels)),
        "tsne_calinski_harabasz": float(
            calinski_harabasz_score(embedding, labels)
        ),
        "tsne_davies_bouldin": float(
            davies_bouldin_score(embedding, labels)
        ),
        "trustworthiness": float(
            trustworthiness(
                tsne_input,
                embedding,
                n_neighbors=neighbors,
            )
        ),
        "label_neighborhood_purity": float(label_purity),
        "score_neighbors": int(neighbors),
    }


def save_embedding(output_dir, condition, embedding, labels, features):
    np.savez_compressed(
        output_dir / ("%s.npz" % condition),
        embedding=embedding,
        labels=labels,
        input_features=features,
    )
    with (output_dir / ("%s.csv" % condition)).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "label", "tsne_x", "tsne_y"])
        for index, (point, label) in enumerate(zip(embedding, labels)):
            writer.writerow([
                index,
                int(label),
                float(point[0]),
                float(point[1]),
            ])


def plot_comparison(results, scores, labels, output_path, dpi):
    classes = np.unique(labels)
    cmap = plt.get_cmap("tab20", max(1, len(classes)))
    class_colors = {
        class_id: cmap(color_id)
        for color_id, class_id in enumerate(classes)
    }

    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    for row, (length_mode, length_title) in enumerate(LENGTH_MODES):
        for col, (representation, representation_title) in enumerate(
            REPRESENTATIONS
        ):
            ax = axes[row, col]
            embedding = results[(length_mode, representation)]
            for class_id in classes:
                mask = labels == class_id
                ax.scatter(
                    embedding[mask, 0],
                    embedding[mask, 1],
                    s=16,
                    alpha=0.78,
                    color=class_colors[class_id],
                    linewidths=0,
                )
            ax.set_title("%s\n%s" % (length_title, representation_title))
            score = scores[(length_mode, representation)]
            ax.text(
                0.02,
                0.02,
                "Sil=%.3f ↑  CH=%.1f ↑  DB=%.3f ↓\n"
                "Trust=%.3f ↑  Purity@%d=%.3f ↑"
                % (
                    score["tsne_silhouette"],
                    score["tsne_calinski_harabasz"],
                    score["tsne_davies_bouldin"],
                    score["trustworthiness"],
                    score["score_neighbors"],
                    score["label_neighborhood_purity"],
                ),
                transform=ax.transAxes,
                fontsize=8,
                verticalalignment="bottom",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.72,
                    "edgecolor": "none",
                    "pad": 2,
                },
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(alpha=0.12)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=class_colors[class_id],
            label=str(int(class_id)),
            markersize=6,
        )
        for class_id in classes
    ]
    fig.legend(
        handles=handles,
        title="PU class",
        loc="center right",
        bbox_to_anchor=(0.995, 0.5),
    )
    fig.suptitle(
        "PU train_1p raw-data t-SNE comparison (no model)",
        fontsize=16,
    )
    fig.tight_layout(rect=(0, 0, 0.92, 0.97))
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_path = Path(args.data_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples, labels = load_parquet(data_path)
    indices = stratified_indices(labels, args.max_samples, args.seed)
    samples = samples[indices]
    labels = labels[indices]

    results = {}
    scores = {}
    summary_rows = []
    for length_mode, _ in LENGTH_MODES:
        length_x = apply_length_mode(samples, length_mode)
        for representation, _ in REPRESENTATIONS:
            condition = "%s_%s" % (length_mode, representation)
            features = make_representation(length_x, representation, args)
            reduced = preprocess_for_tsne(features, args)
            embedding = run_tsne(reduced, args)
            score = compute_scores(reduced, embedding, labels, args)
            results[(length_mode, representation)] = embedding
            scores[(length_mode, representation)] = score
            save_embedding(
                output_dir,
                condition,
                embedding,
                labels,
                features,
            )
            summary_rows.append([
                condition,
                features.shape[0],
                features.shape[1],
                reduced.shape[1],
                score["pca_silhouette"],
                score["tsne_silhouette"],
                score["tsne_calinski_harabasz"],
                score["tsne_davies_bouldin"],
                score["trustworthiness"],
                score["label_neighborhood_purity"],
                score["score_neighbors"],
            ])
            print(
                "%s: samples=%d raw_dim=%d tsne_input_dim=%d "
                "silhouette=%.4f trustworthiness=%.4f purity@%d=%.4f"
                % (
                    condition,
                    features.shape[0],
                    features.shape[1],
                    reduced.shape[1],
                    score["tsne_silhouette"],
                    score["trustworthiness"],
                    score["score_neighbors"],
                    score["label_neighborhood_purity"],
                )
            )

    with (output_dir / "processing_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "condition",
            "samples",
            "raw_dimension",
            "tsne_input_dimension",
            "pca_silhouette",
            "tsne_silhouette",
            "tsne_calinski_harabasz",
            "tsne_davies_bouldin",
            "trustworthiness",
            "label_neighborhood_purity",
            "score_neighbors",
        ])
        writer.writerows(summary_rows)

    output_path = output_dir / "pu_train_1p_raw_tsne_comparison.png"
    plot_comparison(results, scores, labels, output_path, args.dpi)
    print("Saved comparison to %s" % output_path)


if __name__ == "__main__":
    main()
