# TimeFreq Visualization Examples

The script supports three independent analyses:

1. t-SNE/UMAP of `time`, `freq`, or concatenated `joint` features.
2. Gradient x Input attribution for frequency bins.
3. Gradient-weighted Attention Rollout for class-related frequency paths.

The attribution methods currently require a fine-tuned `timefreq` checkpoint
using `freq_tokenizer: global_fft`. Attention rollout additionally requires
`freq_position_encoding: harmonic_pope`.

## Complete Example

```bash
python notebooks/visualize_timefreq.py \
  --checkpoint log/timefreq/timefreq_default-68f41428/finetune/PU/best_finetune.pt \
  --dataset PU \
  --split test \
  --feature_branch freq \
  --methods tsne umap \
  --max_samples 2000 \
  --saliency_samples 256 \
  --saliency_target true \
  --attention_samples 64 \
  --attention_batch_size 2 \
  --attention_target true \
  --attention_classes 0 1 2 \
  --top_k 20
```

By default, files are saved under:

```text
CHECKPOINT_DIRECTORY/visualizations/test/
```

UMAP is optional:

```bash
pip install umap-learn
```

## 1. Feature Clustering

Visualize only the frequency branch:

```bash
python notebooks/visualize_timefreq.py \
  --checkpoint PATH/TO/best_finetune.pt \
  --dataset PU \
  --feature_branch freq \
  --methods tsne \
  --max_samples 2000 \
  --saliency_samples 0 \
  --attention_samples 0
```

Use `--feature_branch time` for time features or `--feature_branch joint` for
the concatenated time-frequency representation.

Outputs:

```text
freq_features.npz
freq_tsne.csv
freq_tsne.png
freq_umap.csv
freq_umap.png
```

## 2. Gradient x Input

This method measures how changing each FFT magnitude changes the selected
frequency-only score:

```text
importance(f) = abs(d score / d FFT(f) * FFT(f))
```

The time feature is replaced with zero before the classifier, so the score is
computed from the frequency branch only.

```bash
python notebooks/visualize_timefreq.py \
  --checkpoint PATH/TO/best_finetune.pt \
  --dataset PU \
  --methods tsne \
  --max_samples 100 \
  --saliency_samples 512 \
  --saliency_target true \
  --attention_samples 0 \
  --top_k 20
```

Target choices:

```text
true         Gradient of the ground-truth class score.
predicted    Gradient of the model's predicted class score.
feature_norm Gradient of the frequency feature norm; does not use the classifier.
```

With `predicted`, per-class aggregation uses the predicted class. With `true`
and `feature_norm`, aggregation uses the ground-truth class.

Outputs:

```text
key_frequency_global.png
key_frequency_by_class.png
key_frequencies_topk.csv
key_frequency_importance.npz
```

Interpretation:

- `key_frequency_global.png`: average important FFT bins over all samples.
- `key_frequency_by_class.png`: one normalized importance row per class.
- `key_frequencies_topk.csv`: top frequencies globally and per class.

## 3. Gradient-Weighted Attention Rollout

For every Transformer layer and head:

```text
weighted_attention = ReLU(attention * d class_score / d attention)
```

Heads are averaged, each layer is mixed equally with its residual identity,
and layer transition matrices are multiplied from the first layer to the last.
The one-dimensional frequency importance is obtained by averaging rollout over
valid query frequencies.

```bash
python notebooks/visualize_timefreq.py \
  --checkpoint PATH/TO/best_finetune.pt \
  --dataset PU \
  --methods tsne \
  --max_samples 100 \
  --saliency_samples 0 \
  --attention_samples 64 \
  --attention_batch_size 2 \
  --attention_target true \
  --attention_classes 0 3 7 \
  --top_k 20
```

`--attention_classes` controls which classes receive a full `F x F` relation
heatmap. It does not limit the samples or the per-class one-dimensional map.
For example, `--attention_classes 0 3 7` writes:

```text
attention_relation_class_0.png
attention_relation_class_3.png
attention_relation_class_7.png
```

A class-specific relation file is generated only if the sampled examples
contain that class. Increase `--attention_samples` if a requested class is
missing.

With `--attention_target predicted`, class aggregation and
`--attention_classes` refer to predicted classes. With `true`, they refer to
ground-truth classes.

Outputs:

```text
attention_rollout_global.png
attention_rollout_by_class.png
attention_relation_global.png
attention_relation_class_<ID>.png
attention_rollout_topk.csv
attention_rollout.npz
```

Relation heatmap axes:

```text
x-axis: key/source frequency supplying information
y-axis: query/destination frequency receiving information
```

The diagonal self-connection is removed from relation heatmaps so that
cross-frequency paths are visible.

## Frequency Axis

The data transform removes the DC component. For `window_seconds = 0.1`:

```text
frequency resolution = 1 / 0.1 = 10 Hz
input bin 1 = 10 Hz
input bin 600 = 6000 Hz
```

## Memory Guidance

Attention has shape:

```text
[batch, heads, frequency_bins, frequency_bins]
```

With 600 bins, four heads, and four layers, attention rollout retains a large
autograd graph. Start with:

```text
--attention_samples 32
--attention_batch_size 1
```

Then increase `--attention_samples` for a more stable class average. Increase
`--attention_batch_size` only when GPU memory allows it.
