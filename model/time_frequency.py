import math
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_from_values(values, embed_dim):
    values = values.reshape(-1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2, device=values.device, dtype=values.dtype)
        * -(math.log(10000.0) / embed_dim)
    )
    pe = torch.zeros(values.numel(), embed_dim, device=values.device, dtype=values.dtype)
    pe[:, 0::2] = torch.sin(values.unsqueeze(1) * div_term)
    pe[:, 1::2] = torch.cos(values.unsqueeze(1) * div_term[:pe[:, 1::2].shape[1]])
    return pe


def _compatible_num_heads(embed_dim, requested_heads):
    requested_heads = int(requested_heads)
    if embed_dim % requested_heads == 0:
        return requested_heads
    for heads in range(min(requested_heads, embed_dim), 0, -1):
        if embed_dim % heads == 0:
            return heads
    return 1


def _make_transformer_encoder(embed_dim, heads, depth, dropout):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=_compatible_num_heads(embed_dim, heads),
        dim_feedforward=4 * embed_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
    )
    return nn.TransformerEncoder(
        encoder_layer,
        num_layers=max(1, int(depth)),
        norm=nn.LayerNorm(embed_dim),
    )


def _masked_mean(tokens, token_mask):
    weights = token_mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _single_channel_args(args):
    branch_args = copy.copy(args)
    branch_args.num_channels = 1
    return branch_args


def _flatten_channel_samples(x, mask=None):
    if x.ndim != 3:
        raise ValueError("Expected input shape [B, C, L], got %s" % (tuple(x.shape),))
    batch_size, num_channels, seq_len = x.shape
    x = x.reshape(batch_size * num_channels, 1, seq_len)
    if mask is not None:
        mask = mask.to(device=x.device, dtype=torch.bool)
        mask = mask.repeat_interleave(num_channels, dim=0)
    return x, mask, batch_size, num_channels


def _mean_channel_features(features, batch_size, num_channels):
    features = features.view(batch_size, num_channels, -1)
    return features.mean(dim=1)


def _make_fft_recon_head(embed_dim, output_bins):
    return nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, int(output_bins)),
    )


def _make_projector(embed_dim, projection_dim):
    return nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.Linear(embed_dim, projection_dim),
    )


def _make_single_classifier(embed_dim, num_classes, dropout):
    if num_classes <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(embed_dim, num_classes),
    )


def _make_dual_classifier(embed_dim, num_classes, dropout):
    if num_classes <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(2 * embed_dim),
        nn.Linear(2 * embed_dim, embed_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(embed_dim, num_classes),
    )


def _masked_time_shift(x, time_mask=None, shift_ratio=0.05):
    if time_mask is None:
        max_shift = int(x.shape[-1] * float(shift_ratio))
        if max_shift <= 0:
            return x.clone()
        shifts = torch.randint(
            -max_shift,
            max_shift + 1,
            (x.size(0),),
            device=x.device,
        )
        shifted = x.clone()
        for batch_id, shift in enumerate(shifts.tolist()):
            shifted[batch_id] = torch.roll(x[batch_id], shifts=shift, dims=-1)
        return shifted

    shifted = torch.zeros_like(x)
    time_mask = time_mask.to(device=x.device, dtype=torch.bool)
    valid_lengths = time_mask.sum(dim=1).detach().cpu().tolist()
    for batch_id, valid_len in enumerate(valid_lengths):
        valid_len = int(valid_len)
        if valid_len <= 0:
            continue
        max_shift = int(valid_len * float(shift_ratio))
        shift = 0
        if max_shift > 0:
            shift = int(torch.randint(
                -max_shift,
                max_shift + 1,
                (1,),
                device=x.device,
            ).item())
        shifted[batch_id, :, :valid_len] = torch.roll(
            x[batch_id, :, :valid_len],
            shifts=shift,
            dims=-1,
        )
    return shifted


def _masked_scale_jitter(x, data_mask=None, scale_std=0.1, jitter_std=0.01):
    valid = None
    if data_mask is not None:
        valid = data_mask.to(device=x.device, dtype=torch.bool).unsqueeze(1)
    scale = torch.normal(
        mean=1.0,
        std=float(scale_std),
        size=(x.size(0), x.size(1), 1),
        device=x.device,
        dtype=x.dtype,
    )
    augmented = x * scale
    if jitter_std > 0:
        augmented = augmented + torch.randn_like(x) * float(jitter_std)
    if valid is not None:
        augmented = augmented.masked_fill(~valid, 0.0)
    return augmented


def _augment_spectrum(x, freq_mask=None, scale_std=0.1, bin_dropout=0.05):
    scale = torch.normal(
        mean=1.0,
        std=float(scale_std),
        size=(x.size(0), x.size(1), 1),
        device=x.device,
        dtype=x.dtype,
    )
    augmented = x * scale
    if x.size(-1) > 1 and bin_dropout > 0:
        drop = torch.rand(
            x.size(0),
            1,
            x.size(-1),
            device=x.device,
        ) < float(bin_dropout)
        augmented = augmented.masked_fill(drop, 0.0)
    if freq_mask is not None:
        valid = freq_mask.to(device=x.device, dtype=torch.bool).unsqueeze(1)
        augmented = augmented.masked_fill(~valid, 0.0)
    return augmented


def _fft_magnitude_targets(time_x, time_mask, output_bins):
    if time_x.ndim != 3 or time_x.size(1) != 1:
        raise ValueError(
            "FFT reconstruction expects flattened [B*C, 1, L] input, got %s"
            % (tuple(time_x.shape),)
        )
    batch_size, _, seq_len = time_x.shape
    output_bins = int(output_bins)
    if time_mask is None:
        valid_lengths = torch.full(
            (batch_size,),
            seq_len,
            device=time_x.device,
            dtype=torch.long,
        )
    else:
        valid_lengths = time_mask.to(device=time_x.device, dtype=torch.bool).sum(dim=1)
        valid_lengths = valid_lengths.to(dtype=torch.long).clamp_min(1)

    target = time_x.new_zeros(batch_size, output_bins)
    valid_mask = torch.zeros(
        batch_size,
        output_bins,
        device=time_x.device,
        dtype=torch.bool,
    )
    for batch_id, valid_len_tensor in enumerate(valid_lengths):
        valid_len = int(valid_len_tensor.item())
        # Per-sample valid lengths may differ, so rFFT targets are padded/truncated.
        fft_mag = (
            torch.fft.rfft(time_x[batch_id, 0, :valid_len].float(), dim=-1).abs()
            / float(valid_len)
        )
        copy_len = min(int(fft_mag.numel()), output_bins)
        if copy_len <= 0:
            continue
        target[batch_id, :copy_len] = fft_mag[:copy_len].to(dtype=target.dtype)
        valid_mask[batch_id, :copy_len] = True
    return target, valid_mask


class ContinuousTimeTokenizer(nn.Module):
    """Patch-by-physical-time tokenizer with selectable point aggregation."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        self.time_patch_seconds = float(args.time_patch_seconds)
        self.patch_aggregation = getattr(args, "time_patch_aggregation", "rbf")

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0")
        if self.patch_aggregation not in ["rbf", "attention"]:
            raise ValueError(
                "time_patch_aggregation must be 'rbf' or 'attention', got %s"
                % self.patch_aggregation
            )

        self.num_time_tokens = max(
            1,
            int(math.ceil(self.window_seconds / self.time_patch_seconds - 1e-9)),
        )
        center = 0.5 * self.time_patch_seconds
        sigma = max(self.time_patch_seconds * 0.25, 1e-6)
        self.point_proj = nn.Linear(self.num_channels, self.embed_dim)
        if self.patch_aggregation == "rbf":
            self.rbf_center = nn.Parameter(torch.full((self.embed_dim,), center))
            self.rbf_log_sigma = nn.Parameter(torch.full((self.embed_dim,), math.log(sigma)))
        else:
            self.attn_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.patch_attention = nn.MultiheadAttention(
                embed_dim=self.embed_dim,
                num_heads=_compatible_num_heads(self.embed_dim, int(args.heads)),
                dropout=float(args.dropout),
                batch_first=True,
            )
            self.patch_attention_norm = nn.LayerNorm(self.embed_dim)
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def _window_plan(self, valid_lengths):
        plans = []
        for valid_len in valid_lengths:
            valid_len = max(1, int(valid_len))
            if valid_len < self.num_time_tokens:
                raise ValueError(
                    "valid time length (%d) is shorter than num_time_tokens (%d)"
                    % (valid_len, self.num_time_tokens)
                )
            windows = []
            dt = self.window_seconds / float(valid_len)
            for window_id in range(self.num_time_tokens):
                start = (window_id * valid_len) // self.num_time_tokens
                end = ((window_id + 1) * valid_len) // self.num_time_tokens
                windows.append((start, end, dt))
            plans.append(windows)
        return plans

    def forward(self, x, time_mask=None):
        if x.ndim != 3:
            raise ValueError("Expected input shape [B, C, L], got %s" % (tuple(x.shape),))
        batch_size, num_channels, seq_len = x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but tokenizer was built for %d"
                % (num_channels, self.num_channels)
            )

        if time_mask is None:
            time_mask = torch.ones(
                batch_size,
                seq_len,
                device=x.device,
                dtype=torch.bool,
            )
        else:
            time_mask = time_mask.to(device=x.device, dtype=torch.bool)

        valid_lengths = time_mask.sum(dim=1).detach().cpu().tolist()
        plans = self._window_plan(valid_lengths)

        segments = []
        segment_masks = []
        segment_times = []
        batch_ids = []
        window_ids = []
        max_segment_len = 1
        for batch_id, windows in enumerate(plans):
            for window_id, (start, end, dt) in enumerate(windows):
                segment = x[batch_id, :, start:end]
                segment_mask = time_mask[batch_id, start:end]
                length = int(segment.shape[-1])
                rel_time = torch.arange(
                    length,
                    device=x.device,
                    dtype=x.dtype,
                ) * float(dt)
                segments.append(segment)
                segment_masks.append(segment_mask)
                segment_times.append(rel_time)
                batch_ids.append(batch_id)
                window_ids.append(window_id)
                max_segment_len = max(max_segment_len, length)

        tokens = x.new_zeros(batch_size, self.num_time_tokens, self.embed_dim)
        token_mask = torch.ones(
            batch_size,
            self.num_time_tokens,
            device=x.device,
            dtype=torch.bool,
        )
        if len(segments) == 0:
            return tokens, token_mask

        segment_tensor = x.new_zeros(len(segments), max_segment_len, self.num_channels)
        segment_valid = torch.zeros(
            len(segments),
            max_segment_len,
            device=x.device,
            dtype=torch.bool,
        )
        time_values = x.new_zeros(len(segments), max_segment_len)
        for index, (segment, segment_mask, rel_time) in enumerate(
            zip(segments, segment_masks, segment_times)
        ):
            length = int(segment.shape[-1])
            segment_tensor[index, :length, :] = segment.transpose(0, 1)
            segment_valid[index, :length] = segment_mask
            time_values[index, :length] = rel_time

        point_features = self.point_proj(segment_tensor)
        time_encoding = _sincos_from_values(
            time_values,
            self.embed_dim,
        ).view(len(segments), max_segment_len, self.embed_dim)
        point_features = point_features + time_encoding

        if self.patch_aggregation == "attention":
            query = self.attn_query.expand(point_features.size(0), -1, -1)
            token_values, _ = self.patch_attention(
                query,
                point_features,
                point_features,
                key_padding_mask=~segment_valid,
                need_weights=False,
            )
            token_values = self.patch_attention_norm(token_values.squeeze(1))
        else:
            sigma = self.rbf_log_sigma.exp().clamp_min(1e-6)
            rbf_logits = -0.5 * (
                (time_values.unsqueeze(-1) - self.rbf_center.view(1, 1, -1))
                / sigma.view(1, 1, -1)
            ) ** 2
            rbf_logits = rbf_logits.masked_fill(
                ~segment_valid.unsqueeze(-1),
                torch.finfo(rbf_logits.dtype).min,
            )
            weights = torch.softmax(rbf_logits, dim=1)
            weights = weights * segment_valid.unsqueeze(-1).to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            token_values = (point_features * weights).sum(dim=1)

        batch_ids = torch.as_tensor(batch_ids, device=x.device, dtype=torch.long)
        window_ids = torch.as_tensor(window_ids, device=x.device, dtype=torch.long)
        tokens[batch_ids, window_ids] = token_values

        positions = torch.arange(
            self.num_time_tokens,
            device=x.device,
            dtype=tokens.dtype,
        )
        tokens = tokens + _sincos_from_values(positions, self.embed_dim).unsqueeze(0)
        tokens = self.pos_drop(tokens)
        return tokens, token_mask


class FrequencyBinTokenizer(nn.Module):
    """One FFT bin per token with log-frequency sin/cos position encoding."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.bin_proj = nn.Linear(self.num_channels, self.embed_dim)
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def forward(self, x, freq_mask=None):
        if x.ndim != 3:
            raise ValueError("Expected input shape [B, C, F], got %s" % (tuple(x.shape),))
        batch_size, num_channels, freq_len = x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but tokenizer was built for %d"
                % (num_channels, self.num_channels)
            )

        if freq_mask is None:
            freq_mask = torch.ones(
                batch_size,
                freq_len,
                device=x.device,
                dtype=torch.bool,
            )
        else:
            freq_mask = freq_mask.to(device=x.device, dtype=torch.bool)

        tokens = self.bin_proj(x.transpose(1, 2))
        freqs = torch.arange(1, freq_len + 1, device=x.device, dtype=tokens.dtype)
        freqs = freqs / self.window_seconds
        max_freq = freqs.max().clamp_min(1.0)
        values = torch.log1p(freqs) / torch.log1p(max_freq)
        values = values * max(1, freq_len - 1)
        tokens = tokens + _sincos_from_values(values, self.embed_dim).unsqueeze(0)
        tokens = self.pos_drop(tokens)
        tokens = tokens.masked_fill(~freq_mask.unsqueeze(-1), 0.0)
        return tokens, freq_mask


class PatchFFTTokenizer(nn.Module):
    """Physical-time local FFT tokenizer for the experimental frequency branch."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        self.time_patch_seconds = float(args.time_patch_seconds)
        self.patch_fft_window = getattr(args, "patch_fft_window", "rect")
        self.log_magnitude = bool(getattr(args, "patch_fft_log_magnitude", True))
        self.num_queries = int(getattr(args, "patch_fft_num_queries", 1))

        if self.num_channels != 1:
            raise ValueError("PatchFFTTokenizer expects single-channel inputs")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0")
        if self.patch_fft_window not in ["rect", "hann"]:
            raise ValueError("patch_fft_window must be 'rect' or 'hann'")
        if self.num_queries <= 0:
            raise ValueError("patch_fft_num_queries must be > 0")

        self.num_time_tokens = max(
            1,
            int(math.ceil(self.window_seconds / self.time_patch_seconds - 1e-9)),
        )
        self.bin_proj = nn.Linear(1, self.embed_dim)
        self.freq_queries = nn.Parameter(torch.zeros(1, self.num_queries, self.embed_dim))
        self.patch_attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=_compatible_num_heads(self.embed_dim, int(args.heads)),
            dropout=float(args.dropout),
            batch_first=True,
        )
        self.patch_attention_norm = nn.LayerNorm(self.embed_dim)
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def _window_plan(self, valid_lengths):
        plans = []
        for valid_len in valid_lengths:
            valid_len = max(0, int(valid_len))
            windows = []
            for window_id in range(self.num_time_tokens):
                start = (window_id * valid_len) // self.num_time_tokens
                end = ((window_id + 1) * valid_len) // self.num_time_tokens
                windows.append((start, end))
            plans.append(windows)
        return plans

    def forward(self, time_x, time_mask=None):
        if time_x.ndim != 3:
            raise ValueError(
                "Expected time_x shape [B, C, L], got %s" % (tuple(time_x.shape),)
            )
        batch_size, num_channels, seq_len = time_x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but PatchFFTTokenizer was built for %d"
                % (num_channels, self.num_channels)
            )

        if time_mask is None:
            time_mask = torch.ones(
                batch_size,
                seq_len,
                device=time_x.device,
                dtype=torch.bool,
            )
        else:
            time_mask = time_mask.to(device=time_x.device, dtype=torch.bool)

        valid_lengths = time_mask.sum(dim=1).detach().cpu().tolist()
        plans = self._window_plan(valid_lengths)
        num_segments = batch_size * self.num_time_tokens

        specs = []
        freqs_hz = []
        segment_ids = []
        patch_mask = torch.zeros(
            num_segments,
            device=time_x.device,
            dtype=torch.bool,
        )
        max_bins = 0
        for batch_id, windows in enumerate(plans):
            valid_len = max(0, int(valid_lengths[batch_id]))
            fs = float(valid_len) / self.window_seconds if valid_len > 0 else 0.0
            for window_id, (start, end) in enumerate(windows):
                segment_id = batch_id * self.num_time_tokens + window_id
                segment_len = max(0, int(end - start))
                if segment_len < 2 or fs <= 0:
                    continue

                segment = time_x[batch_id, 0, start:end].float()
                if self.patch_fft_window == "hann":
                    window = torch.hann_window(
                        segment_len,
                        periodic=True,
                        device=time_x.device,
                        dtype=segment.dtype,
                    )
                    segment = segment * window

                spec = torch.fft.rfft(segment, dim=-1).abs() / float(segment_len)
                spec = spec[1:]
                if spec.numel() == 0:
                    continue
                if self.log_magnitude:
                    spec = torch.log1p(spec)

                bin_indices = torch.arange(
                    1,
                    spec.numel() + 1,
                    device=time_x.device,
                    dtype=spec.dtype,
                )
                freq_hz = bin_indices * (fs / float(segment_len))

                specs.append(spec)
                freqs_hz.append(freq_hz)
                segment_ids.append(segment_id)
                patch_mask[segment_id] = True
                max_bins = max(max_bins, int(spec.numel()))

        tokens = time_x.new_zeros(batch_size, self.num_time_tokens, self.embed_dim)
        token_mask = patch_mask.view(batch_size, self.num_time_tokens)
        if max_bins <= 0:
            return tokens, token_mask

        local_mag = time_x.new_zeros(num_segments, max_bins)
        local_freq_hz = time_x.new_zeros(num_segments, max_bins)
        local_mask = torch.zeros(
            num_segments,
            max_bins,
            device=time_x.device,
            dtype=torch.bool,
        )
        for spec, freq_hz, segment_id in zip(specs, freqs_hz, segment_ids):
            num_bins = int(spec.numel())
            local_mag[segment_id, :num_bins] = spec.to(dtype=local_mag.dtype)
            local_freq_hz[segment_id, :num_bins] = freq_hz.to(dtype=local_freq_hz.dtype)
            local_mask[segment_id, :num_bins] = True

        local_tokens = self.bin_proj(local_mag.unsqueeze(-1))
        valid_rows = local_mask.sum(dim=1) > 0
        if valid_rows.any():
            nyquist = time_x.new_zeros(num_segments)
            valid_lengths_tensor = time_mask.sum(dim=1).to(dtype=time_x.dtype)
            sample_nyquist = valid_lengths_tensor / self.window_seconds * 0.5
            nyquist = sample_nyquist.repeat_interleave(self.num_time_tokens)
            denom = torch.log1p(nyquist).clamp_min(1e-6).unsqueeze(1)
            values = torch.log1p(local_freq_hz) / denom
            pos_embed = _sincos_from_values(
                values,
                self.embed_dim,
            ).view(num_segments, max_bins, self.embed_dim)
            local_tokens = local_tokens + pos_embed

        local_tokens = self.pos_drop(local_tokens)
        local_tokens = local_tokens.masked_fill(~local_mask.unsqueeze(-1), 0.0)

        valid_indices = torch.nonzero(valid_rows, as_tuple=False).flatten()
        query = self.freq_queries.expand(valid_indices.numel(), -1, -1)
        query_out, _ = self.patch_attention(
            query,
            local_tokens.index_select(0, valid_indices),
            local_tokens.index_select(0, valid_indices),
            key_padding_mask=~local_mask.index_select(0, valid_indices),
            need_weights=False,
        )
        query_out = self.patch_attention_norm(query_out)
        if self.num_queries == 1:
            patch_values = query_out.squeeze(1)
        else:
            patch_values = query_out.mean(dim=1)

        flat_tokens = time_x.new_zeros(num_segments, self.embed_dim)
        flat_tokens[valid_indices] = patch_values.to(dtype=flat_tokens.dtype)
        tokens = flat_tokens.view(batch_size, self.num_time_tokens, self.embed_dim)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return tokens, token_mask


class FFTPatchConvTokenizer(nn.Module):
    """Global FFT tokenizer that encodes fixed-bin frequency patches with Conv1d."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        self.freq_max_bins = int(getattr(args, "freq_max_bins", 0))
        self.patch_size = int(getattr(args, "freq_patch_size", 16))

        if self.num_channels != 1:
            raise ValueError("FFTPatchConvTokenizer expects single-channel inputs")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.freq_max_bins < 0:
            raise ValueError("freq_max_bins must be >= 0")
        if self.patch_size <= 0:
            raise ValueError("freq_patch_size must be > 0")

        self.patch_proj = nn.Conv1d(
            in_channels=2,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def _prepare_time_mask(self, time_x, time_mask):
        batch_size, _, seq_len = time_x.shape
        if time_mask is None:
            return torch.ones(
                batch_size,
                seq_len,
                device=time_x.device,
                dtype=torch.bool,
            )
        return time_mask.to(device=time_x.device, dtype=torch.bool)

    def _frequency_grid(self, time_x, time_mask=None):
        if time_x.ndim != 3:
            raise ValueError(
                "Expected time_x shape [B, C, L], got %s" % (tuple(time_x.shape),)
            )
        batch_size, num_channels, _ = time_x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but FFTPatchConvTokenizer was built for %d"
                % (num_channels, self.num_channels)
            )

        time_mask = self._prepare_time_mask(time_x, time_mask)
        valid_lengths = time_mask.sum(dim=1).to(dtype=torch.long)
        if self.freq_max_bins > 0:
            freq_len = self.freq_max_bins
        else:
            non_dc_bins = torch.div(valid_lengths, 2, rounding_mode="floor")
            freq_len = int(non_dc_bins.max().item()) if batch_size > 0 else 0

        padded_len = self.patch_size
        if freq_len > 0:
            padded_len = int(math.ceil(freq_len / self.patch_size)) * self.patch_size

        magnitudes = time_x.new_zeros(batch_size, padded_len)
        log_freq_pos = time_x.new_zeros(batch_size, padded_len)
        bin_mask = torch.zeros(
            batch_size,
            padded_len,
            device=time_x.device,
            dtype=torch.bool,
        )
        if freq_len <= 0:
            return magnitudes, log_freq_pos, bin_mask

        for batch_id, valid_len_tensor in enumerate(valid_lengths.detach().cpu().tolist()):
            valid_len = int(valid_len_tensor)
            if valid_len < 2:
                continue

            spec = (
                torch.fft.rfft(time_x[batch_id, 0, :valid_len].float(), dim=-1).abs()
                / float(valid_len)
            )
            spec = spec[1:]
            copy_len = min(int(spec.numel()), freq_len)
            if copy_len <= 0:
                continue

            magnitudes[batch_id, :copy_len] = spec[:copy_len].to(dtype=magnitudes.dtype)
            freq_hz = (
                torch.arange(
                    1,
                    copy_len + 1,
                    device=time_x.device,
                    dtype=log_freq_pos.dtype,
                )
                / self.window_seconds
            )
            nyquist_hz = max(float(valid_len) / self.window_seconds * 0.5, 1.0)
            denom = math.log1p(nyquist_hz)
            log_freq_pos[batch_id, :copy_len] = torch.log1p(freq_hz) / denom
            bin_mask[batch_id, :copy_len] = True

        return magnitudes, log_freq_pos, bin_mask

    def _patchify_grid(self, magnitudes, log_freq_pos, bin_mask):
        mag_patches = magnitudes.unfold(1, self.patch_size, self.patch_size).contiguous()
        pos_patches = log_freq_pos.unfold(1, self.patch_size, self.patch_size).contiguous()
        bin_patch_mask = bin_mask.unfold(1, self.patch_size, self.patch_size).contiguous()
        patch_mask = bin_patch_mask.any(dim=-1)
        return mag_patches, pos_patches, bin_patch_mask, patch_mask

    def spectrum_patches(self, time_x, time_mask=None):
        magnitudes, log_freq_pos, bin_mask = self._frequency_grid(time_x, time_mask)
        mag_patches, _, bin_patch_mask, patch_mask = self._patchify_grid(
            magnitudes,
            log_freq_pos,
            bin_mask,
        )
        return mag_patches, patch_mask, bin_patch_mask

    def forward(self, time_x, time_mask=None):
        magnitudes, log_freq_pos, bin_mask = self._frequency_grid(time_x, time_mask)
        _, _, _, patch_mask = self._patchify_grid(
            magnitudes,
            log_freq_pos,
            bin_mask,
        )
        conv_input = torch.stack([magnitudes, log_freq_pos], dim=1)
        tokens = self.patch_proj(conv_input).transpose(1, 2).contiguous()
        tokens = self.pos_drop(tokens)
        tokens = tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)
        return tokens, patch_mask


class TimeFrequencyFeatureMixin:
    def _encode_transformer(self, encoder, tokens, token_mask):
        key_padding_mask = ~token_mask
        empty_rows = token_mask.sum(dim=1) == 0
        if empty_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False

        encoded = encoder(tokens, src_key_padding_mask=key_padding_mask)
        encoded = encoded.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return encoded

    def encode_time_feature(self, time_x, time_mask=None):
        tokens, token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
        encoded = self._encode_transformer(self.time_encoder, tokens, token_mask)
        return _masked_mean(encoded, token_mask)

    def encode_frequency_feature(self, freq_x, freq_mask=None):
        tokens, token_mask = self.freq_tokenizer(freq_x, freq_mask=freq_mask)
        encoded = self._encode_transformer(self.freq_encoder, tokens, token_mask)
        return _masked_mean(encoded, token_mask)

    def encode_patch_frequency_feature(self, time_x, time_mask=None):
        tokens, token_mask = self.freq_tokenizer(time_x, time_mask=time_mask)
        encoded = self._encode_transformer(self.freq_encoder, tokens, token_mask)
        return _masked_mean(encoded, token_mask)


class TimeOnlyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.shift_ratio = float(args.augment_shift_ratio)
        self.scale_std = float(args.augment_scale_std)
        self.jitter_std = float(args.augment_jitter_std)

        branch_args = _single_channel_args(args)
        self.time_tokenizer = ContinuousTimeTokenizer(branch_args)
        time_layers = int(getattr(args, "time_transformer_layers", args.depth))
        self.time_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            time_layers,
            float(args.dropout),
        )
        self.time_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.head = _make_single_classifier(
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("time_only expects a dict batch from pad_time_collate")
        return batch["time_x"], batch.get("time_mask")

    def forward(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        features = self.encode_time_feature(time_x, time_mask=time_mask)
        return _mean_channel_features(features, batch_size, num_channels)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        time_x, time_mask = self._unpack(batch)
        x_aug1 = _masked_time_shift(
            time_x,
            time_mask=time_mask,
            shift_ratio=self.shift_ratio,
        )
        x_aug2 = _masked_scale_jitter(
            time_x,
            data_mask=time_mask,
            scale_std=self.scale_std,
            jitter_std=self.jitter_std,
        )
        x_aug1, mask1, batch_size, num_channels = _flatten_channel_samples(
            x_aug1,
            time_mask,
        )
        x_aug2, mask2, _, _ = _flatten_channel_samples(
            x_aug2,
            time_mask,
        )
        feature1 = self.encode_time_feature(x_aug1, time_mask=mask1)
        feature2 = self.encode_time_feature(x_aug2, time_mask=mask2)
        feature1 = _mean_channel_features(feature1, batch_size, num_channels)
        feature2 = _mean_channel_features(feature2, batch_size, num_channels)
        z1 = self.time_projector(feature1)
        z2 = self.time_projector(feature2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)


class TimeFFTReconstructionBackbone(TimeOnlyBackbone):
    """Time-only pretraining head that reconstructs raw rFFT magnitudes."""

    def __init__(self, args):
        super().__init__(args)
        self.fft_recon_bins = int(args.time_fft_recon_bins)
        if self.fft_recon_bins <= 0:
            raise ValueError("time_fft_recon_bins must be > 0")
        self.fft_recon_head = _make_fft_recon_head(
            self.embed_dim,
            self.fft_recon_bins,
        )

    def fft_recon_pretrain(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, _, _ = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        pred_fft_mag = self.fft_recon_head(time_feature)
        target_fft_mag, fft_valid_mask = _fft_magnitude_targets(
            time_x,
            time_mask,
            self.fft_recon_bins,
        )
        target_fft_mag = target_fft_mag.to(dtype=pred_fft_mag.dtype)
        loss = F.smooth_l1_loss(
            pred_fft_mag,
            target_fft_mag,
            reduction="none",
        )
        loss = (
            loss * fft_valid_mask.to(dtype=loss.dtype)
        ).sum() / fft_valid_mask.sum().clamp_min(1).to(dtype=loss.dtype)
        return {
            "loss": loss,
            "fft_recon_loss": loss,
            "pred_fft_mag": pred_fft_mag,
            "target_fft_mag": target_fft_mag,
        }


class FrequencyOnlyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.scale_std = float(args.augment_scale_std)
        self.shift_ratio = float(args.augment_shift_ratio)
        self.jitter_std = float(args.augment_jitter_std)
        self.freq_bin_dropout = float(getattr(args, "freq_bin_dropout", 0.05))
        self.freq_tokenizer_name = getattr(args, "freq_tokenizer", "global_fft")
        self.use_patch_fft = self.freq_tokenizer_name == "patch_fft"
        self.use_fft_patch_conv = self.freq_tokenizer_name == "fft_patch_conv"
        self.use_model_fft = self.use_patch_fft or self.use_fft_patch_conv

        branch_args = _single_channel_args(args)
        if self.use_patch_fft:
            self.freq_tokenizer = PatchFFTTokenizer(branch_args)
        elif self.use_fft_patch_conv:
            self.freq_tokenizer = FFTPatchConvTokenizer(branch_args)
        else:
            self.freq_tokenizer = FrequencyBinTokenizer(branch_args)
        freq_layers = int(getattr(args, "freq_transformer_layers", args.depth))
        self.freq_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            freq_layers,
            float(args.dropout),
        )
        self.freq_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.head = _make_single_classifier(
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("freq_only expects a dict batch from pad_frequency_collate")
        if self.use_model_fft:
            time_x = batch.get("time_x")
            if time_x is None:
                raise KeyError(
                    "freq_only with model-side FFT tokenizer expects a batch "
                    "containing time_x/time_mask"
                )
            return time_x, batch.get("time_mask")
        freq_x = batch.get("freq_x", batch.get("x"))
        if freq_x is None:
            raise KeyError("freq_only batch must contain freq_x")
        return freq_x, batch.get("freq_mask")

    def forward(self, batch):
        x, mask = self._unpack(batch)
        x, mask, batch_size, num_channels = _flatten_channel_samples(
            x,
            mask,
        )
        if self.use_model_fft:
            features = self.encode_patch_frequency_feature(x, time_mask=mask)
        else:
            features = self.encode_frequency_feature(x, freq_mask=mask)
        return _mean_channel_features(features, batch_size, num_channels)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        if self.use_model_fft:
            time_x, time_mask = self._unpack(batch)
            x_aug1 = _masked_time_shift(
                time_x,
                time_mask=time_mask,
                shift_ratio=self.shift_ratio,
            )
            x_aug2 = _masked_scale_jitter(
                time_x,
                data_mask=time_mask,
                scale_std=self.scale_std,
                jitter_std=self.jitter_std,
            )
            x_aug1, mask1, batch_size, num_channels = _flatten_channel_samples(
                x_aug1,
                time_mask,
            )
            x_aug2, mask2, _, _ = _flatten_channel_samples(
                x_aug2,
                time_mask,
            )
            feature1 = self.encode_patch_frequency_feature(x_aug1, time_mask=mask1)
            feature2 = self.encode_patch_frequency_feature(x_aug2, time_mask=mask2)
            feature1 = _mean_channel_features(feature1, batch_size, num_channels)
            feature2 = _mean_channel_features(feature2, batch_size, num_channels)
            z1 = self.freq_projector(feature1)
            z2 = self.freq_projector(feature2)
            return F.normalize(z1, dim=1), F.normalize(z2, dim=1)

        freq_x, freq_mask = self._unpack(batch)
        x_aug1 = _augment_spectrum(
            freq_x,
            freq_mask=freq_mask,
            scale_std=self.scale_std,
            bin_dropout=self.freq_bin_dropout,
        )
        x_aug2 = _augment_spectrum(
            freq_x,
            freq_mask=freq_mask,
            scale_std=self.scale_std,
            bin_dropout=self.freq_bin_dropout,
        )
        x_aug1, mask1, batch_size, num_channels = _flatten_channel_samples(
            x_aug1,
            freq_mask,
        )
        x_aug2, mask2, _, _ = _flatten_channel_samples(
            x_aug2,
            freq_mask,
        )
        feature1 = self.encode_frequency_feature(x_aug1, freq_mask=mask1)
        feature2 = self.encode_frequency_feature(x_aug2, freq_mask=mask2)
        feature1 = _mean_channel_features(feature1, batch_size, num_channels)
        feature2 = _mean_channel_features(feature2, batch_size, num_channels)
        z1 = self.freq_projector(feature1)
        z2 = self.freq_projector(feature2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)


class TimeFrequencyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.freq_tokenizer_name = getattr(args, "freq_tokenizer", "global_fft")
        self.use_patch_fft = self.freq_tokenizer_name == "patch_fft"
        self.use_fft_patch_conv = self.freq_tokenizer_name == "fft_patch_conv"
        self.use_model_fft = self.use_patch_fft or self.use_fft_patch_conv

        branch_args = _single_channel_args(args)
        self.time_tokenizer = ContinuousTimeTokenizer(branch_args)
        if self.use_patch_fft:
            self.freq_tokenizer = PatchFFTTokenizer(branch_args)
        elif self.use_fft_patch_conv:
            self.freq_tokenizer = FFTPatchConvTokenizer(branch_args)
        else:
            self.freq_tokenizer = FrequencyBinTokenizer(branch_args)
        time_layers = int(getattr(args, "time_transformer_layers", args.depth))
        freq_layers = int(getattr(args, "freq_transformer_layers", args.depth))
        self.time_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            time_layers,
            float(args.dropout),
        )
        self.freq_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            freq_layers,
            float(args.dropout),
        )
        self.time_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.freq_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.head = _make_dual_classifier(
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("timefreq expects a dict batch from pad_timefreq_collate")
        if self.use_model_fft:
            if "time_x" not in batch:
                raise KeyError(
                    "timefreq with model-side FFT tokenizer expects a batch "
                    "containing time_x/time_mask"
                )
            return (
                batch["time_x"],
                batch.get("time_mask"),
                None,
                None,
            )
        return (
            batch["time_x"],
            batch.get("time_mask"),
            batch["freq_x"],
            batch.get("freq_mask"),
        )

    def forward(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        if self.use_model_fft:
            freq_feature = self.encode_patch_frequency_feature(time_x, time_mask=time_mask)
            freq_batch_size = batch_size
            freq_num_channels = num_channels
        else:
            freq_x, freq_mask, freq_batch_size, freq_num_channels = _flatten_channel_samples(
                freq_x,
                freq_mask,
            )
            freq_feature = self.encode_frequency_feature(freq_x, freq_mask=freq_mask)
        time_feature = _mean_channel_features(time_feature, batch_size, num_channels)
        freq_feature = _mean_channel_features(
            freq_feature,
            freq_batch_size,
            freq_num_channels,
        )
        return torch.cat([time_feature, freq_feature], dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        if self.use_model_fft:
            freq_feature = self.encode_patch_frequency_feature(time_x, time_mask=time_mask)
            freq_batch_size = batch_size
            freq_num_channels = num_channels
        else:
            freq_x, freq_mask, freq_batch_size, freq_num_channels = _flatten_channel_samples(
                freq_x,
                freq_mask,
            )
            freq_feature = self.encode_frequency_feature(freq_x, freq_mask=freq_mask)
        time_feature = _mean_channel_features(time_feature, batch_size, num_channels)
        freq_feature = _mean_channel_features(
            freq_feature,
            freq_batch_size,
            freq_num_channels,
        )
        z_time = self.time_projector(time_feature)
        z_freq = self.freq_projector(freq_feature)
        return F.normalize(z_time, dim=1), F.normalize(z_freq, dim=1)
