# TimeFreq Finetune t-SNE

Extract features from `log/timefreq/timefreq_seed42_800bins` finetune checkpoints
and draw t-SNE on selected finetune subsets.

Default checkpoint:

```text
log/timefreq/timefreq_seed42_800bins/finetune/<DATASET>/best_finetune.pt
```

Default data root is auto-detected from common local locations. In this
workspace it resolves to:

```text
/data1/PHMFD-data-prepocessing/Process_data
```

## Examples

```bash
python notebooks/visualize_timefreq_finetune_tsne.py \
  --dataset PU \
  --subset 1p \
  --feature_branch joint
```

```bash
python notebooks/visualize_timefreq_finetune_tsne.py \
  --dataset PU \
  --subset 5shot \
  --feature_branch joint
```

```bash
python notebooks/visualize_timefreq_finetune_tsne.py \
  --dataset PU \
  --subset 10shot \
  --feature_branch joint
```

```bash
python notebooks/visualize_timefreq_finetune_tsne.py \
  --dataset PU \
  --subset test \
  --feature_branch joint
```

Valid subsets:

```text
1p      -> train_1p.parquet
5shot   -> train_5shot.parquet
10shot  -> train_10shot.parquet
test    -> test.parquet
```

Valid feature branches:

```text
freq
time
joint
```

Outputs are written by default to:

```text
visualizations/timefreq_finetune_tsne/<DATASET>/<SUBSET>_<BRANCH>/
```

Each output directory contains:

```text
features_tsne.npz
tsne.csv
tsne.png
```

The scatter plot uses:

```python
bar_cmap = sns.cubehelix_palette(as_cmap=True)
```

