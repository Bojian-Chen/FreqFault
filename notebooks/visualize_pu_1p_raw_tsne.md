# PU 1p Raw-Data t-SNE

This visualization does not load a model or checkpoint. It reads the same
samples from `PU/train_1p.parquet` and compares:

```text
Input length:
  complete 0.1 s / 6400 points
  complete 0.1 s resampled to 1024 points
  first 1024 original points / 0.016 s

Representation:
  time
  global FFT: first 800 non-DC bins
  patch FFT: 16 time patches x 32 non-DC bins
```

Run:

```bash
python notebooks/visualize_pu_1p_raw_tsne.py
```

Use at most 140 stratified samples for a faster preview:

```bash
python notebooks/visualize_pu_1p_raw_tsne.py \
  --max_samples 140 \
  --perplexity 20 \
  --output_dir visualizations/pu_1p_raw_tsne_preview
```

Processing for every panel:

```text
raw data
-> selected length treatment
-> per-sample z-score
-> selected time/FFT representation
-> feature-wise StandardScaler
-> PCA to at most 50 dimensions
-> t-SNE
```

Main output:

```text
visualizations/pu_1p_raw_tsne/pu_train_1p_raw_tsne_comparison.png
```

The directory also contains one CSV and NPZ file for each panel and
`processing_summary.csv`.

## Scores

`processing_summary.csv` includes:

```text
pca_silhouette
  Label separation before t-SNE, after scaling/PCA. Higher is better.

tsne_silhouette
  Label separation in the 2D t-SNE embedding. Range is roughly [-1, 1];
  higher is better.

tsne_calinski_harabasz
  Between-class versus within-class dispersion. Higher is better.

tsne_davies_bouldin
  Class overlap in 2D. Lower is better.

trustworthiness
  Preservation of high-dimensional local neighbors in 2D. Range [0, 1];
  higher is better.

label_neighborhood_purity
  Fraction of the nearest 2D neighbors that have the same label. Higher is
  better.
```

Change the neighborhood size with:

```bash
python notebooks/visualize_pu_1p_raw_tsne.py --score_neighbors 10
```

There is intentionally no single combined score. Class separation and
high-dimensional neighborhood preservation measure different properties, and
a visually separated t-SNE can still have low trustworthiness.
