import math
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_band_edges(value):
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [
        float(item.strip())
        for item in str(value).split(",")
        if item.strip()
    ]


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


def _make_projector(input_dim, hidden_dim, projection_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, projection_dim),
    )


def _make_classifier(input_dim, hidden_dim, num_classes, dropout):
    if num_classes <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, num_classes),
    )


def _single_channel_args(args):
    branch_args = copy.copy(args)
    branch_args.num_channels = 1
    return branch_args


def _flatten_stft_channels(stft_x, stft_bin_mask, stft_band_mask, stft_freqs):
    if stft_x.ndim != 5:
        raise ValueError("Expected stft_x shape [B, bands, C, F, T], got %s" % (tuple(stft_x.shape),))
    batch_size, num_bands, num_channels, freq_len, time_len = stft_x.shape
    stft_x = stft_x.permute(0, 2, 1, 3, 4).contiguous()
    stft_x = stft_x.view(batch_size * num_channels, num_bands, 1, freq_len, time_len)
    stft_bin_mask = stft_bin_mask.repeat_interleave(num_channels, dim=0)
    stft_band_mask = stft_band_mask.repeat_interleave(num_channels, dim=0)
    stft_freqs = stft_freqs.repeat_interleave(num_channels, dim=0)
    return (
        stft_x,
        stft_bin_mask,
        stft_band_mask,
        stft_freqs,
        batch_size,
        num_channels,
    )


def _mean_channel_features(features, batch_size, num_channels):
    features = features.view(batch_size, num_channels, -1)
    return features.mean(dim=1)


def _augment_stft(x, bin_mask=None, band_mask=None, scale_std=0.1,
                  jitter_std=0.01, bin_dropout=0.05):
    scale = torch.normal(
        mean=1.0,
        std=float(scale_std),
        size=(x.size(0), x.size(1), x.size(2), 1, 1),
        device=x.device,
        dtype=x.dtype,
    )
    augmented = x * scale
    if jitter_std > 0:
        augmented = augmented + torch.randn_like(x) * float(jitter_std)
    if bin_dropout > 0:
        drop = torch.rand(
            x.size(0),
            x.size(1),
            1,
            x.size(3),
            1,
            device=x.device,
        ) < float(bin_dropout)
        augmented = augmented.masked_fill(drop, 0.0)
    if bin_mask is not None:
        valid = bin_mask.to(device=x.device, dtype=torch.bool).unsqueeze(2).unsqueeze(-1)
        augmented = augmented.masked_fill(~valid, 0.0)
    if band_mask is not None:
        valid_band = band_mask.to(device=x.device, dtype=torch.bool).view(
            x.size(0),
            x.size(1),
            1,
            1,
            1,
        )
        augmented = augmented.masked_fill(~valid_band, 0.0)
    return augmented


class STFTBandViT(nn.Module):
    def __init__(self, args, band_edges_hz):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.patch_freq_bins = int(args.stft_patch_freq_bins)
        self.patch_time_frames = int(args.stft_patch_time_frames)
        self.cls_tokens = int(args.stft_cls_tokens)
        self.window_seconds = float(args.window_seconds)
        self.stft_window_seconds = float(args.stft_window_seconds)
        self.stft_stride_seconds = float(args.stft_stride_seconds)
        self.max_freq_hz = max(float(band_edges_hz[-1]), 1.0)

        if self.patch_freq_bins <= 0:
            raise ValueError("stft_patch_freq_bins must be > 0")
        if self.patch_time_frames <= 0:
            raise ValueError("stft_patch_time_frames must be > 0")
        if self.cls_tokens <= 0:
            raise ValueError("stft_cls_tokens must be > 0")

        patch_dim = self.num_channels * self.patch_freq_bins * self.patch_time_frames
        self.patch_proj = nn.Linear(patch_dim, self.embed_dim)
        self.encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            int(getattr(args, "stft_transformer_layers", args.depth)),
            float(args.dropout),
        )
        self.pos_drop = nn.Dropout(p=float(args.dropout))

    def _pad_to_patch_grid(self, x, bin_mask, freqs):
        freq_len = int(x.shape[-2])
        time_len = int(x.shape[-1])
        freq_pad = (-freq_len) % self.patch_freq_bins
        time_pad = (-time_len) % self.patch_time_frames
        if freq_pad or time_pad:
            x = F.pad(x, (0, time_pad, 0, freq_pad))
            bin_mask = F.pad(bin_mask, (0, freq_pad), value=False)
            freqs = F.pad(freqs, (0, freq_pad), value=0.0)
        return x, bin_mask, freqs

    def _patchify(self, x, bin_mask, freqs):
        x, bin_mask, freqs = self._pad_to_patch_grid(x, bin_mask, freqs)
        batch_size, channels, freq_len, time_len = x.shape

        patches = x.unfold(2, self.patch_freq_bins, self.patch_freq_bins)
        patches = patches.unfold(3, self.patch_time_frames, self.patch_time_frames)
        num_freq_patches = patches.shape[2]
        num_time_patches = patches.shape[3]
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.view(batch_size, num_freq_patches * num_time_patches, -1)

        freq_patch_mask = bin_mask.unfold(1, self.patch_freq_bins, self.patch_freq_bins).any(dim=-1)
        time_mask = torch.ones(batch_size, time_len, device=x.device, dtype=torch.bool)
        time_patch_mask = time_mask.unfold(1, self.patch_time_frames, self.patch_time_frames).any(dim=-1)
        patch_mask = (
            freq_patch_mask.unsqueeze(2) &
            time_patch_mask.unsqueeze(1)
        ).reshape(batch_size, -1)

        freq_values = freqs.unfold(1, self.patch_freq_bins, self.patch_freq_bins)
        freq_weights = bin_mask.unfold(1, self.patch_freq_bins, self.patch_freq_bins).to(dtype=x.dtype)
        freq_centers = (
            freq_values * freq_weights
        ).sum(dim=-1) / freq_weights.sum(dim=-1).clamp_min(1.0)
        freq_centers = freq_centers.unsqueeze(2).expand(-1, -1, num_time_patches).reshape(batch_size, -1)

        time_centers = (
            torch.arange(num_time_patches, device=x.device, dtype=x.dtype)
            * self.patch_time_frames
            + (self.patch_time_frames - 1) * 0.5
        )
        time_centers = (
            time_centers * self.stft_stride_seconds
            + 0.5 * self.stft_window_seconds
        )
        time_centers = time_centers.view(1, 1, num_time_patches)
        time_centers = time_centers.expand(batch_size, num_freq_patches, -1).reshape(batch_size, -1)

        return patches, patch_mask, freq_centers, time_centers

    def _pos_embed(self, freq_centers, time_centers):
        freq_values = torch.log1p(freq_centers.clamp_min(0.0)) / math.log1p(self.max_freq_hz)
        time_values = time_centers / max(self.window_seconds, 1e-6)
        freq_pos = _sincos_from_values(
            freq_values.to(dtype=time_centers.dtype),
            self.embed_dim,
        ).view(freq_centers.shape[0], freq_centers.shape[1], self.embed_dim)
        time_pos = _sincos_from_values(
            time_values,
            self.embed_dim,
        ).view(time_centers.shape[0], time_centers.shape[1], self.embed_dim)
        return freq_pos + time_pos

    def forward(self, x, bin_mask, freqs, cls_token):
        patches, patch_mask, freq_centers, time_centers = self._patchify(x, bin_mask, freqs)
        patch_tokens = self.patch_proj(patches)
        patch_tokens = patch_tokens + self._pos_embed(freq_centers, time_centers)
        patch_tokens = self.pos_drop(patch_tokens)
        patch_tokens = patch_tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)

        batch_size = x.size(0)
        cls_tokens = cls_token.unsqueeze(0).expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, patch_tokens], dim=1)
        cls_mask = torch.ones(batch_size, self.cls_tokens, device=x.device, dtype=torch.bool)
        token_mask = torch.cat([cls_mask, patch_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~token_mask)
        return encoded[:, :self.cls_tokens, :]


class STFTViTBackbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.num_channels = int(args.num_channels)
        self.scale_std = float(args.augment_scale_std)
        self.jitter_std = float(args.augment_jitter_std)
        self.bin_dropout = float(getattr(args, "freq_bin_dropout", 0.05))
        self.band_edges_hz = _parse_band_edges(
            getattr(args, "stft_band_edges_hz", "0,1000,2000,4000,8000,12000")
        )
        if len(self.band_edges_hz) < 2:
            raise ValueError("stft_band_edges_hz must contain at least two values")
        self.num_bands = len(self.band_edges_hz) - 1
        self.cls_tokens = int(args.stft_cls_tokens)
        self.feature_dim = self.num_bands * self.cls_tokens * self.embed_dim

        branch_args = _single_channel_args(args)
        self.band_encoders = nn.ModuleList([
            STFTBandViT(branch_args, self.band_edges_hz)
            for _ in range(self.num_bands)
        ])
        self.band_cls_tokens = nn.Parameter(
            torch.zeros(self.num_bands, self.cls_tokens, self.embed_dim)
        )
        nn.init.trunc_normal_(self.band_cls_tokens, std=0.02)

        self.stft_projector = _make_projector(
            self.feature_dim,
            self.embed_dim,
            self.projection_dim,
        )
        self.head = _make_classifier(
            self.feature_dim,
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("stft_vit expects a dict batch from pad_stft_collate")
        return (
            batch["stft_x"],
            batch["stft_bin_mask"],
            batch["stft_band_mask"],
            batch["stft_freqs"],
        )

    def encode_stft_feature(self, stft_x, stft_bin_mask, stft_band_mask, stft_freqs):
        band_outputs = []
        for band_id, encoder in enumerate(self.band_encoders):
            cls = encoder(
                stft_x[:, band_id],
                stft_bin_mask[:, band_id],
                stft_freqs[:, band_id],
                self.band_cls_tokens[band_id],
            )
            valid_band = stft_band_mask[:, band_id].to(device=stft_x.device, dtype=torch.bool)
            cls = cls.masked_fill(~valid_band.view(-1, 1, 1), 0.0)
            band_outputs.append(cls.reshape(stft_x.size(0), -1))
        return torch.cat(band_outputs, dim=1)

    def forward(self, batch):
        stft_x, stft_bin_mask, stft_band_mask, stft_freqs = self._unpack(batch)
        stft_x, stft_bin_mask, stft_band_mask, stft_freqs, batch_size, num_channels = (
            _flatten_stft_channels(stft_x, stft_bin_mask, stft_band_mask, stft_freqs)
        )
        features = self.encode_stft_feature(
            stft_x,
            stft_bin_mask,
            stft_band_mask,
            stft_freqs,
        )
        return _mean_channel_features(features, batch_size, num_channels)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        stft_x, stft_bin_mask, stft_band_mask, stft_freqs = self._unpack(batch)
        aug1 = _augment_stft(
            stft_x,
            bin_mask=stft_bin_mask,
            band_mask=stft_band_mask,
            scale_std=self.scale_std,
            jitter_std=self.jitter_std,
            bin_dropout=self.bin_dropout,
        )
        aug2 = _augment_stft(
            stft_x,
            bin_mask=stft_bin_mask,
            band_mask=stft_band_mask,
            scale_std=self.scale_std,
            jitter_std=self.jitter_std,
            bin_dropout=self.bin_dropout,
        )
        aug1, mask1, band_mask1, freqs1, batch_size, num_channels = _flatten_stft_channels(
            aug1,
            stft_bin_mask,
            stft_band_mask,
            stft_freqs,
        )
        aug2, mask2, band_mask2, freqs2, _, _ = _flatten_stft_channels(
            aug2,
            stft_bin_mask,
            stft_band_mask,
            stft_freqs,
        )
        feature1 = self.encode_stft_feature(
            aug1,
            mask1,
            band_mask1,
            freqs1,
        )
        feature2 = self.encode_stft_feature(
            aug2,
            mask2,
            band_mask2,
            freqs2,
        )
        feature1 = _mean_channel_features(feature1, batch_size, num_channels)
        feature2 = _mean_channel_features(feature2, batch_size, num_channels)
        z1 = self.stft_projector(feature1)
        z2 = self.stft_projector(feature2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)
