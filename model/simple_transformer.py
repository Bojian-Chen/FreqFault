import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_position_encoding(num_tokens, d_model, device, dtype):
    positions = torch.arange(
        num_tokens,
        device=device,
        dtype=torch.float32,
    ).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(
            0,
            d_model,
            2,
            device=device,
            dtype=torch.float32,
        )
        * (-math.log(10000.0) / float(d_model))
    )
    encoding = torch.zeros(
        num_tokens,
        d_model,
        device=device,
        dtype=torch.float32,
    )
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    if d_model > 1:
        encoding[:, 1::2] = torch.cos(
            positions * frequencies[:encoding[:, 1::2].shape[1]]
        )
    return encoding.to(dtype=dtype).unsqueeze(0)


class SimpleTransformerBackbone(nn.Module):
    """Small patch Transformer for input-processing comparisons."""

    def __init__(self, args):
        super().__init__()
        self.input_len = int(args.cnn_baseline_input_len)
        self.input_representation = str(
            args.cnn_baseline_input_representation
        )
        self.patch_size = int(args.simple_transformer_patch_size)
        self.stft_patch_freq_bins = int(args.stft_patch_freq_bins)
        self.stft_patch_time_frames = int(args.stft_patch_time_frames)
        self.d_model = int(args.simple_transformer_d_model)
        self.num_classes = int(args.num_classes)

        self.patch_projection = nn.Linear(self.patch_size, self.d_model)
        self.stft_patch_projection = nn.Conv2d(
            in_channels=1,
            out_channels=self.d_model,
            kernel_size=(
                self.stft_patch_freq_bins,
                self.stft_patch_time_frames,
            ),
            stride=(
                self.stft_patch_freq_bins,
                self.stft_patch_time_frames,
            ),
        )
        self.input_norm = nn.LayerNorm(self.d_model)
        self.pos_drop = nn.Dropout(float(args.dropout))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(args.simple_transformer_heads),
            dim_feedforward=(
                int(args.simple_transformer_ffn_multiplier) * self.d_model
            ),
            dropout=float(args.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(args.simple_transformer_layers),
            norm=nn.LayerNorm(self.d_model),
        )
        self.feature_dropout = nn.Dropout(float(args.dropout))
        self.head = (
            nn.Linear(self.d_model, self.num_classes)
            if self.num_classes > 0
            else None
        )

    def _unpack(self, x):
        if isinstance(x, dict):
            if self.input_representation == "stft":
                return x
            if self.input_representation != "global_fft":
                raise TypeError(
                    "SimpleTransformer received a dict for %s input"
                    % self.input_representation
                )
            freq_x = x.get("freq_x")
            if freq_x is None:
                raise KeyError("global_fft input requires freq_x")
            return freq_x, x.get("freq_mask")
        return x

    def _encode_tokens(self, tokens, token_mask=None):
        positions = _sincos_position_encoding(
            tokens.shape[1],
            self.d_model,
            tokens.device,
            tokens.dtype,
        )
        tokens = self.pos_drop(tokens + positions)
        if token_mask is not None:
            tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        encoded = self.encoder(
            tokens,
            src_key_padding_mask=(
                None if token_mask is None else ~token_mask
            ),
        )
        if token_mask is None:
            return encoded.mean(dim=1)
        weights = token_mask.to(dtype=encoded.dtype).unsqueeze(-1)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def _forward_stft(self, batch):
        stft_x = batch.get("stft_x")
        bin_mask = batch.get("stft_bin_mask")
        band_mask = batch.get("stft_band_mask")
        if stft_x is None or bin_mask is None or band_mask is None:
            raise KeyError(
                "STFT input requires stft_x, stft_bin_mask, and stft_band_mask"
            )
        if stft_x.ndim != 5:
            raise ValueError(
                "Expected stft_x [B,bands,C,F,T], got %s"
                % (tuple(stft_x.shape),)
            )
        batch_size, num_bands, num_channels, freq_len, time_len = stft_x.shape
        freq_pad = (-freq_len) % self.stft_patch_freq_bins
        time_pad = (-time_len) % self.stft_patch_time_frames
        if freq_pad or time_pad:
            stft_x = F.pad(stft_x, (0, time_pad, 0, freq_pad))
            bin_mask = F.pad(bin_mask, (0, freq_pad), value=False)

        padded_freq_len = int(stft_x.shape[-2])
        padded_time_len = int(stft_x.shape[-1])
        grid = stft_x.reshape(
            batch_size * num_bands * num_channels,
            1,
            padded_freq_len,
            padded_time_len,
        )
        tokens = self.stft_patch_projection(grid)
        num_freq_tokens = int(tokens.shape[-2])
        num_time_tokens = int(tokens.shape[-1])
        tokens = tokens.view(
            batch_size,
            num_bands,
            num_channels,
            self.d_model,
            num_freq_tokens,
            num_time_tokens,
        )
        tokens = tokens.permute(0, 1, 2, 4, 5, 3).contiguous()
        tokens = tokens.view(batch_size, -1, self.d_model)
        tokens = self.input_norm(tokens)

        freq_patch_mask = bin_mask.unfold(
            -1,
            self.stft_patch_freq_bins,
            self.stft_patch_freq_bins,
        ).any(dim=-1)
        token_mask = (
            band_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            & freq_patch_mask.unsqueeze(2).unsqueeze(-1)
        )
        token_mask = token_mask.expand(
            -1,
            -1,
            num_channels,
            -1,
            num_time_tokens,
        ).reshape(batch_size, -1)
        if not token_mask.any(dim=1).all():
            raise ValueError("Each STFT sample must contain at least one valid patch")
        return self._encode_tokens(tokens, token_mask)

    def _prepare_length(self, x, value_mask=None):
        input_len = int(x.shape[-1])
        if self.input_representation == "time":
            if input_len != self.input_len:
                raise ValueError(
                    "SimpleTransformer input length is %d, expected %d"
                    % (input_len, self.input_len)
                )
            return x, None
        if value_mask is None:
            value_mask = torch.ones(
                x.shape[0],
                input_len,
                device=x.device,
                dtype=torch.bool,
            )
        else:
            value_mask = value_mask.to(device=x.device, dtype=torch.bool)
            if value_mask.shape != (x.shape[0], input_len):
                raise ValueError(
                    "Expected value mask shape %s, got %s"
                    % ((x.shape[0], input_len), tuple(value_mask.shape))
                )
        if input_len < self.input_len:
            pad_len = self.input_len - input_len
            return (
                F.pad(x, (0, pad_len)),
                F.pad(value_mask, (0, pad_len), value=False),
            )
        if input_len > self.input_len:
            return x[..., :self.input_len], value_mask[..., :self.input_len]
        return x, value_mask

    def forward(self, x):
        x = self._unpack(x)
        if self.input_representation == "stft":
            return self._forward_stft(x)
        value_mask = None
        if isinstance(x, tuple):
            x, value_mask = x
        if x.ndim != 3:
            raise ValueError(
                "SimpleTransformer expects [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        x, value_mask = self._prepare_length(x, value_mask)
        batch_size, num_channels, seq_len = x.shape
        x = x.reshape(batch_size * num_channels, seq_len)
        if value_mask is not None:
            value_mask = value_mask.repeat_interleave(num_channels, dim=0)

        padded_len = int(math.ceil(seq_len / self.patch_size)) * self.patch_size
        if padded_len > seq_len:
            pad_len = padded_len - seq_len
            x = F.pad(x, (0, pad_len))
            if value_mask is not None:
                value_mask = F.pad(value_mask, (0, pad_len), value=False)
        tokens = x.unfold(-1, self.patch_size, self.patch_size)
        tokens = self.input_norm(self.patch_projection(tokens))
        token_mask = None
        if value_mask is not None:
            token_mask = value_mask.unfold(
                -1,
                self.patch_size,
                self.patch_size,
            ).any(dim=-1)
            if not token_mask.any(dim=1).all():
                raise ValueError("Each sample must contain at least one valid patch")
        features = self._encode_tokens(tokens, token_mask)
        features = features.view(batch_size, num_channels, self.d_model)
        return features.mean(dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(self.feature_dropout(features))

    def classify(self, x):
        return self.predict(self.forward(x))
