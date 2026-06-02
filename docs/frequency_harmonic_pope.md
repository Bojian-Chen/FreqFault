# Frequency Harmonic PoPE Notes

This note explains the frequency-side harmonic PoPE implementation used by
`global_fft` when:

```yaml
freq_position_encoding: harmonic_pope
```

The implementation is in `model/time_frequency_common.py`:

- `_parse_harmonic_ratios`
- `_apply_rope`
- `HarmonicPoPEEncoderLayer`

The CLI knobs are defined in `cli_args/time_frequency.py`:

```yaml
freq_pope_harmonics: "2,3,4,5"
freq_pope_sigma: 0.08
freq_rope_base: 1000.0
```

## High-Level Idea

For `global_fft`, each retained FFT bin is a token. Harmonic PoPE puts frequency
coordinates into the frequency Transformer attention instead of only adding a
sin/cos embedding to the token.

The attention score is:

```text
score_ij =
    RoPE(Q_i) * RoPE(K_j) / sqrt(d)
  + harmonic_bias_ij
```

There is no distance bias in the current code. The only pairwise bias is the
harmonic bias.

## Frequency Coordinates

For a sequence with `seq_len` FFT-bin tokens, the code constructs bin
frequencies as:

```python
freqs = torch.arange(1, seq_len + 1) / window_seconds
log_freqs = torch.log(freqs)
```

The DC bin is already excluded by the tokenizer, so bin index starts from the
first non-DC FFT bin.

For RoPE, the log-frequency coordinate is normalized:

```python
norm_log_freqs = (log_freqs - log_freqs[0]) / (log_freqs[-1] - log_freqs[0])
rope_positions = norm_log_freqs * max(1, seq_len - 1)
```

So RoPE sees a normalized log-frequency position, not raw Hz.

## freq_pope_harmonics

`freq_pope_harmonics` controls the target frequency ratios used by harmonic
bias.

Default:

```yaml
freq_pope_harmonics: "2,3,4,5"
```

This means:

```text
R = {2, 3, 4, 5}
```

The model builds soft pairwise features for whether two frequency bins are near:

```text
f_i / f_j ~= 2
f_i / f_j ~= 3
f_i / f_j ~= 4
f_i / f_j ~= 5
```

All ratios must be greater than 1. The code rejects `1` or smaller values.

## freq_pope_sigma

`freq_pope_sigma` is the matching width for harmonic ratios in log-ratio space.

For ratio `r`, the harmonic feature for bin pair `(i, j)` is:

```latex
h_{ij}^{(r)} =
\exp\left[
-\frac{1}{2}
\left(
\frac{
\left| \log(f_i / f_j) \right| - \log r
}{\sigma}
\right)^2
\right]
```

where:

```text
sigma = freq_pope_sigma
r in freq_pope_harmonics
```

Equivalent notation:

```latex
\Delta_{ij}^{(r)}
=
\left| \log f_i - \log f_j \right| - \log r
```

```latex
h_{ij}^{(r)}
=
\exp\left(
-\frac{1}{2}
\left(
\frac{\Delta_{ij}^{(r)}}{\sigma}
\right)^2
\right)
```

Interpretation:

- If `f_i / f_j` is close to `r`, then `h` is close to 1.
- If the ratio is far from `r`, then `h` decays toward 0.
- Smaller `freq_pope_sigma` means stricter harmonic matching.
- Larger `freq_pope_sigma` means broader harmonic matching.

This is a soft Gaussian-kernel match, not a hard equality check.

## Harmonic Bias

After computing harmonic features for all configured ratios, the code combines
them with learnable per-head weights:

```python
harmonic_bias = torch.einsum(
    "ijr,hr->hij",
    harmonic_features,
    self.harmonic_weight,
).unsqueeze(0)
```

Formula:

```latex
b_{ij}^{(h)}
=
\sum_{r \in R}
w_{h,r} h_{ij}^{(r)}
```

where:

- `h` is the attention head index.
- `r` is one configured harmonic ratio.
- `w_{h,r}` is learned.

This bias is then added directly to the attention score:

```latex
\mathrm{score}_{ij}^{(h)}
=
\frac{
\mathrm{RoPE}(Q_i^{(h)}) \mathrm{RoPE}(K_j^{(h)})^\top
}{\sqrt{d}}
+
b_{ij}^{(h)}
```

The bias depends on frequency coordinates and learned head-specific weights. It
does not depend on token content directly.

## freq_rope_base

`freq_rope_base` controls the frequency scale of RoPE phase rotation.

The code computes:

```python
theta = exp(arange(0, head_dim, 2) * -(log(freq_rope_base) / head_dim))
phase = rope_positions * theta
```

Equivalent form:

```latex
\theta_k =
\mathrm{base}^{-\frac{2k}{d}}
```

```latex
\phi_{i,k} =
p_i \theta_k
```

where:

- `base` is `freq_rope_base`.
- `p_i` is the normalized log-frequency position for bin `i`.
- `d` is the per-head dimension.

Then even and odd Q/K dimensions are rotated as complex pairs.

Interpretation:

- Smaller `freq_rope_base` makes RoPE phase change more aggressively across
  log-frequency positions.
- Larger `freq_rope_base` makes RoPE phase change more slowly.
- It affects the content-dependent Q/K dot product.
- It does not affect the harmonic bias term.

## RoPE vs Harmonic Bias

RoPE and harmonic bias are complementary.

RoPE:

```text
Q = Linear(tokens)
K = Linear(tokens)
Q = RoPE(Q, log-frequency)
K = RoPE(K, log-frequency)
```

It gives the Q/K dot product continuous frequency-position awareness. It tells
attention that two bins have some relative position in log-frequency space.

Harmonic bias:

```text
score_ij += harmonic_bias_ij
```

It adds an explicit soft prior for ratio relationships such as 2x, 3x, 4x, and
5x. It is not a generic distance term.

The difference:

```text
RoPE:
  continuous log-frequency position structure
  enters through Q/K
  content-dependent after projection

harmonic_bias:
  explicit harmonic-ratio prior
  added directly to attention score
  coordinate-dependent and head-weighted
```

Using only RoPE lets the model learn relative frequency-position structure, but
does not explicitly encode harmonic ratios. Using only harmonic bias gives a
ratio prior but loses the more general continuous position encoding. Together,
they provide both:

```text
continuous log-frequency structure + explicit harmonic-ratio prior
```

## Parameter Sensitivity Priority

For sensitivity analysis, `freq_pope_sigma` is usually more important than
`freq_rope_base` because it directly controls how strict the harmonic matching
is.

Recommended first-pass values:

```yaml
freq_pope_sigma: 0.04
freq_pope_sigma: 0.08
freq_pope_sigma: 0.12
```

`freq_rope_base` can often be fixed initially:

```yaml
freq_rope_base: 1000.0
```

Then sweep `freq_rope_base` only if harmonic PoPE is useful but unstable or
hard to tune.
