import copy
import math

import torch
import torch.nn as nn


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
    if token_mask is None:
        return tokens.mean(dim=1)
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


class TimeFrequencyFeatureMixin:
    def _encode_transformer(self, encoder, tokens, token_mask):
        if token_mask is None:
            return encoder(tokens)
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
