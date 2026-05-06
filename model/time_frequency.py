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


class LocalTimeFrequencyPatchTokenizer(nn.Module):
    """Aligned overlapping time patches with per-patch FFT bin aggregation."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        self.patch_seconds = float(args.time_patch_seconds)
        self.stride_seconds = float(getattr(args, "timefreq_patch_stride_seconds", 0.01))
        self.freq_max_hz = float(getattr(args, "timefreq_freq_max_hz", 6000.0))
        self.freq_bins = int(getattr(args, "timefreq_freq_bins", 120))
        self.patch_aggregation = getattr(args, "time_patch_aggregation", "attention")

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0")
        if self.stride_seconds <= 0:
            raise ValueError("timefreq_patch_stride_seconds must be > 0")
        if self.patch_seconds > self.window_seconds:
            raise ValueError("time_patch_seconds cannot exceed window_seconds for timefreq")
        if self.freq_max_hz <= 0:
            raise ValueError("timefreq_freq_max_hz must be > 0")
        if self.freq_bins <= 0:
            raise ValueError("timefreq_freq_bins must be > 0")
        if self.patch_aggregation not in ["rbf", "attention"]:
            raise ValueError(
                "time_patch_aggregation must be 'rbf' or 'attention', got %s"
                % self.patch_aggregation
            )

        span = self.window_seconds - self.patch_seconds
        self.num_patches = int(math.floor(span / self.stride_seconds + 1e-9)) + 1
        self.num_patches = max(1, self.num_patches)

        center = 0.5 * self.patch_seconds
        sigma = max(self.patch_seconds * 0.25, 1e-6)
        self.time_point_proj = nn.Linear(self.num_channels, self.embed_dim)
        if self.patch_aggregation == "rbf":
            self.rbf_center = nn.Parameter(torch.full((self.embed_dim,), center))
            self.rbf_log_sigma = nn.Parameter(torch.full((self.embed_dim,), math.log(sigma)))
        else:
            self.time_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.time_attention = nn.MultiheadAttention(
                embed_dim=self.embed_dim,
                num_heads=_compatible_num_heads(self.embed_dim, int(args.heads)),
                dropout=float(args.dropout),
                batch_first=True,
            )
            self.time_attention_norm = nn.LayerNorm(self.embed_dim)

        self.freq_bin_proj = nn.Linear(self.num_channels, self.embed_dim)
        self.freq_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.freq_attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=_compatible_num_heads(self.embed_dim, int(args.heads)),
            dropout=float(args.dropout),
            batch_first=True,
        )
        self.freq_attention_norm = nn.LayerNorm(self.embed_dim)
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def _extract_time_segments(self, x, time_mask):
        batch_size, _, seq_len = x.shape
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
        segments = []
        segment_masks = []
        segment_times = []
        sample_rates = []
        patch_mask_values = []
        max_segment_len = 1

        for batch_id, valid_len in enumerate(valid_lengths):
            valid_len = max(1, int(valid_len))
            sample_rate = float(valid_len) / self.window_seconds
            patch_len = max(2, int(round(self.patch_seconds * sample_rate)))
            dt = 1.0 / sample_rate
            for patch_id in range(self.num_patches):
                start_seconds = float(patch_id) * self.stride_seconds
                start = int(round(start_seconds * sample_rate))
                end = min(start + patch_len, valid_len)
                if start >= valid_len or end <= start:
                    segment = x.new_zeros(self.num_channels, 1)
                    segment_mask = torch.zeros(1, device=x.device, dtype=torch.bool)
                    rel_time = x.new_zeros(1)
                else:
                    segment = x[batch_id, :, start:end]
                    segment_mask = time_mask[batch_id, start:end]
                    rel_time = torch.arange(
                        int(segment.shape[-1]),
                        device=x.device,
                        dtype=x.dtype,
                    ) * float(dt)
                valid_points = int(segment_mask.sum().item())
                patch_mask_values.append(valid_points >= 2)
                segments.append(segment)
                segment_masks.append(segment_mask)
                segment_times.append(rel_time)
                sample_rates.append(sample_rate)
                max_segment_len = max(max_segment_len, int(segment.shape[-1]))

        num_segments = len(segments)
        segment_tensor = x.new_zeros(num_segments, max_segment_len, self.num_channels)
        segment_valid = torch.zeros(
            num_segments,
            max_segment_len,
            device=x.device,
            dtype=torch.bool,
        )
        time_values = x.new_zeros(num_segments, max_segment_len)
        for index, (segment, segment_mask, rel_time) in enumerate(
            zip(segments, segment_masks, segment_times)
        ):
            length = int(segment.shape[-1])
            segment_tensor[index, :length, :] = segment.transpose(0, 1)
            segment_valid[index, :length] = segment_mask
            time_values[index, :length] = rel_time

        patch_mask = torch.as_tensor(
            patch_mask_values,
            device=x.device,
            dtype=torch.bool,
        ).view(batch_size, self.num_patches)
        sample_rates = x.new_tensor(sample_rates)
        return segment_tensor, segment_valid, time_values, sample_rates, patch_mask

    def _safe_key_padding_mask(self, token_mask):
        key_padding_mask = ~token_mask
        empty_rows = token_mask.sum(dim=1) == 0
        if empty_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False
        return key_padding_mask

    def _encode_time_segments(self, segment_tensor, segment_valid, time_values):
        point_features = self.time_point_proj(segment_tensor)
        time_encoding = _sincos_from_values(
            time_values,
            self.embed_dim,
        ).view(segment_tensor.size(0), segment_tensor.size(1), self.embed_dim)
        point_features = point_features + time_encoding

        if self.patch_aggregation == "attention":
            query = self.time_query.expand(point_features.size(0), -1, -1)
            token_values, _ = self.time_attention(
                query,
                point_features,
                point_features,
                key_padding_mask=self._safe_key_padding_mask(segment_valid),
                need_weights=False,
            )
            return self.time_attention_norm(token_values.squeeze(1))

        sigma = self.rbf_log_sigma.exp().clamp_min(1e-6)
        rbf_logits = -0.5 * (
            (time_values.unsqueeze(-1) - self.rbf_center.view(1, 1, -1))
            / sigma.view(1, 1, -1)
        ) ** 2
        rbf_logits = rbf_logits.masked_fill(
            ~segment_valid.unsqueeze(-1),
            torch.finfo(rbf_logits.dtype).min,
        )
        empty_rows = segment_valid.sum(dim=1) == 0
        if empty_rows.any():
            rbf_logits = rbf_logits.clone()
            rbf_logits[empty_rows, 0, :] = 0.0
        weights = torch.softmax(rbf_logits, dim=1)
        weights = weights * segment_valid.unsqueeze(-1).to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (point_features * weights).sum(dim=1)

    def _encode_frequency_segments(self, segment_tensor, segment_valid, sample_rates):
        num_segments = int(segment_tensor.size(0))
        fft_len = int(segment_tensor.size(1))
        spectra = torch.fft.rfft(
            segment_tensor.transpose(1, 2).float(),
            dim=-1,
        ).abs()
        spectra = spectra[:, :, 1:]
        copy_bins = min(self.freq_bins, int(spectra.shape[-1]))

        freq_values = segment_tensor.new_zeros(num_segments, self.freq_bins, self.num_channels)
        freq_mask = torch.zeros(
            num_segments,
            self.freq_bins,
            device=segment_tensor.device,
            dtype=torch.bool,
        )
        hz_values = segment_tensor.new_zeros(num_segments, self.freq_bins)
        if copy_bins > 0:
            freq_values[:, :copy_bins, :] = spectra[:, :, :copy_bins].transpose(1, 2)
            bin_ids = torch.arange(
                1,
                copy_bins + 1,
                device=segment_tensor.device,
                dtype=segment_tensor.dtype,
            )
            hz = sample_rates.to(device=segment_tensor.device, dtype=segment_tensor.dtype).unsqueeze(1)
            hz = hz * bin_ids.unsqueeze(0) / float(max(fft_len, 1))
            valid_bins = hz <= self.freq_max_hz
            valid_segments = segment_valid.sum(dim=1).unsqueeze(1) >= 2
            valid_bins = valid_bins & valid_segments
            freq_mask[:, :copy_bins] = valid_bins
            hz_values[:, :copy_bins] = hz

        freq_values = torch.log1p(freq_values)
        valid_weights = freq_mask.unsqueeze(-1).to(dtype=freq_values.dtype)
        valid_count = valid_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        freq_mean = (freq_values * valid_weights).sum(dim=1, keepdim=True) / valid_count
        freq_var = (
            ((freq_values - freq_mean) ** 2) * valid_weights
        ).sum(dim=1, keepdim=True) / valid_count
        freq_values = (freq_values - freq_mean) / freq_var.sqrt().clamp_min(1e-6)
        freq_values = freq_values.masked_fill(~freq_mask.unsqueeze(-1), 0.0)

        bin_features = self.freq_bin_proj(freq_values)
        pos_values = torch.log1p(hz_values.clamp_min(0.0)) / math.log1p(self.freq_max_hz)
        pos_values = pos_values * max(1, self.freq_bins - 1)
        bin_features = bin_features + _sincos_from_values(
            pos_values,
            self.embed_dim,
        ).view(num_segments, self.freq_bins, self.embed_dim)
        bin_features = bin_features.masked_fill(~freq_mask.unsqueeze(-1), 0.0)

        query = self.freq_query.expand(num_segments, -1, -1)
        token_values, _ = self.freq_attention(
            query,
            bin_features,
            bin_features,
            key_padding_mask=self._safe_key_padding_mask(freq_mask),
            need_weights=False,
        )
        return self.freq_attention_norm(token_values.squeeze(1))

    def forward(self, x, time_mask=None):
        if x.ndim != 3:
            raise ValueError("Expected input shape [B, C, L], got %s" % (tuple(x.shape),))
        batch_size, num_channels, _ = x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but tokenizer was built for %d"
                % (num_channels, self.num_channels)
            )

        segments, segment_valid, time_values, sample_rates, patch_mask = (
            self._extract_time_segments(x, time_mask)
        )
        time_tokens = self._encode_time_segments(segments, segment_valid, time_values)
        freq_tokens = self._encode_frequency_segments(segments, segment_valid, sample_rates)

        time_tokens = time_tokens.view(batch_size, self.num_patches, self.embed_dim)
        freq_tokens = freq_tokens.view(batch_size, self.num_patches, self.embed_dim)
        positions = torch.arange(
            self.num_patches,
            device=x.device,
            dtype=time_tokens.dtype,
        )
        patch_pos = _sincos_from_values(positions, self.embed_dim).unsqueeze(0)
        time_tokens = self.pos_drop(time_tokens + patch_pos)
        freq_tokens = self.pos_drop(freq_tokens + patch_pos)
        time_tokens = time_tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)
        freq_tokens = freq_tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)
        return time_tokens, freq_tokens, patch_mask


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


class FrequencyOnlyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.scale_std = float(args.augment_scale_std)
        self.freq_bin_dropout = float(getattr(args, "freq_bin_dropout", 0.05))

        branch_args = _single_channel_args(args)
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
        freq_x = batch.get("freq_x", batch.get("x"))
        if freq_x is None:
            raise KeyError("freq_only batch must contain freq_x")
        return freq_x, batch.get("freq_mask")

    def forward(self, batch):
        freq_x, freq_mask = self._unpack(batch)
        freq_x, freq_mask, batch_size, num_channels = _flatten_channel_samples(
            freq_x,
            freq_mask,
        )
        features = self.encode_frequency_feature(freq_x, freq_mask=freq_mask)
        return _mean_channel_features(features, batch_size, num_channels)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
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

        branch_args = _single_channel_args(args)
        self.patch_tokenizer = LocalTimeFrequencyPatchTokenizer(branch_args)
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
            raise TypeError("timefreq expects a dict batch from pad_time_collate")
        return batch["time_x"], batch.get("time_mask")

    def _encode_patch_features(self, time_x, time_mask=None):
        time_tokens, freq_tokens, patch_mask = self.patch_tokenizer(
            time_x,
            time_mask=time_mask,
        )
        time_tokens = self._encode_transformer(
            self.time_encoder,
            time_tokens,
            patch_mask,
        )
        freq_tokens = self._encode_transformer(
            self.freq_encoder,
            freq_tokens,
            patch_mask,
        )
        return time_tokens, freq_tokens, patch_mask

    def _mean_channel_sequence(self, features, batch_size, num_channels):
        features = features.view(
            batch_size,
            num_channels,
            self.patch_tokenizer.num_patches,
            self.embed_dim,
        )
        return features.mean(dim=1)

    def _mean_channel_mask(self, patch_mask, batch_size, num_channels):
        patch_mask = patch_mask.view(
            batch_size,
            num_channels,
            self.patch_tokenizer.num_patches,
        )
        return patch_mask.any(dim=1)

    def forward(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_tokens, freq_tokens, patch_mask = self._encode_patch_features(
            time_x,
            time_mask=time_mask,
        )
        time_tokens = self._mean_channel_sequence(time_tokens, batch_size, num_channels)
        freq_tokens = self._mean_channel_sequence(freq_tokens, batch_size, num_channels)
        patch_mask = self._mean_channel_mask(patch_mask, batch_size, num_channels)
        time_feature = _masked_mean(time_tokens, patch_mask)
        freq_feature = _masked_mean(freq_tokens, patch_mask)
        return torch.cat([time_feature, freq_feature], dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_tokens, freq_tokens, patch_mask = self._encode_patch_features(
            time_x,
            time_mask=time_mask,
        )
        time_tokens = self._mean_channel_sequence(time_tokens, batch_size, num_channels)
        freq_tokens = self._mean_channel_sequence(freq_tokens, batch_size, num_channels)
        patch_mask = self._mean_channel_mask(patch_mask, batch_size, num_channels)

        global_time = _masked_mean(time_tokens, patch_mask)
        global_freq = _masked_mean(freq_tokens, patch_mask)

        local_time = self.time_projector(time_tokens)
        local_freq = self.freq_projector(freq_tokens)
        global_time = self.time_projector(global_time)
        global_freq = self.freq_projector(global_freq)
        return (
            F.normalize(local_time, dim=-1),
            F.normalize(local_freq, dim=-1),
            F.normalize(global_time, dim=1),
            F.normalize(global_freq, dim=1),
        )
