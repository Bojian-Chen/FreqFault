import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.frequency_moe import FrequencyMoEBackbone
from model.frequency_moe import _compatible_num_heads
from model.frequency_moe import _sincos_from_values


class PhysicalTimeTokenizer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.window_seconds = float(args.window_seconds)
        self.time_patch_seconds = float(args.time_patch_seconds)
        conv_dim = int(getattr(args, "time_token_conv_dim", 0) or self.embed_dim)

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.time_patch_seconds <= 0:
            raise ValueError("time_patch_seconds must be > 0")

        self.num_time_tokens = max(
            1,
            int(math.ceil(self.window_seconds / self.time_patch_seconds - 1e-9)),
        )
        self.encoder = nn.Sequential(
            nn.Conv1d(self.num_channels, conv_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(p=float(args.dropout)),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(conv_dim, self.embed_dim)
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
            for window_id in range(self.num_time_tokens):
                start = (window_id * valid_len) // self.num_time_tokens
                end = ((window_id + 1) * valid_len) // self.num_time_tokens
                windows.append((start, end))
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
        batch_ids = []
        window_ids = []
        max_segment_len = 1
        for batch_id, windows in enumerate(plans):
            for window_id, (start, end) in enumerate(windows):
                segment = x[batch_id, :, start:end]
                segment_mask = time_mask[batch_id, start:end]
                segments.append(segment)
                segment_masks.append(segment_mask)
                batch_ids.append(batch_id)
                window_ids.append(window_id)
                max_segment_len = max(max_segment_len, int(segment.shape[-1]))

        tokens = x.new_zeros(batch_size, self.num_time_tokens, self.embed_dim)
        token_mask = torch.ones(
            batch_size,
            self.num_time_tokens,
            device=x.device,
            dtype=torch.bool,
        )
        if len(segments) == 0:
            return tokens, token_mask

        segment_tensor = x.new_zeros(len(segments), self.num_channels, max_segment_len)
        segment_valid = torch.zeros(
            len(segments),
            max_segment_len,
            device=x.device,
            dtype=torch.bool,
        )
        for index, (segment, segment_mask) in enumerate(zip(segments, segment_masks)):
            length = int(segment.shape[-1])
            segment_tensor[index, :, :length] = segment
            segment_valid[index, :length] = segment_mask

        encoded = self.encoder(segment_tensor)
        weights = segment_valid.to(dtype=encoded.dtype).unsqueeze(1)
        pooled = (encoded * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
        token_values = self.proj(pooled)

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


class TimeFrequencyBackbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.num_classes = int(args.num_classes)
        self.time_tokenizer = PhysicalTimeTokenizer(args)
        freq_args = copy.copy(args)
        freq_args.num_classes = 0
        self.freq_moe = FrequencyMoEBackbone(freq_args)
        self.modality_embed = nn.Parameter(torch.zeros(2, self.embed_dim))

        heads = _compatible_num_heads(self.embed_dim, int(args.heads))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=heads,
            dim_feedforward=4 * self.embed_dim,
            dropout=float(args.dropout),
            activation="gelu",
            batch_first=True,
        )
        self.shared_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=max(1, int(getattr(args, "timefreq_transformer_layers", 1))),
            norm=nn.LayerNorm(self.embed_dim),
        )
        self.head = (
            nn.Linear(self.embed_dim, self.num_classes)
            if self.num_classes > 0 else None
        )
        nn.init.trunc_normal_(self.modality_embed, std=0.02)

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("timefreq_moe expects a dict batch from pad_timefreq_collate")
        return (
            batch["time_x"],
            batch.get("time_mask"),
            batch["freq_x"],
            batch.get("freq_mask"),
        )

    def _encode_shared(self, tokens, token_mask):
        key_padding_mask = ~token_mask
        empty_rows = token_mask.sum(dim=1) == 0
        if empty_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False

        encoded = self.shared_encoder(tokens, src_key_padding_mask=key_padding_mask)
        encoded = encoded.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return encoded

    def _pool(self, tokens, token_mask):
        weights = token_mask.to(dtype=tokens.dtype).unsqueeze(-1)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def encode_time_tokens(self, time_x, time_mask=None):
        tokens, token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
        tokens = tokens + self.modality_embed[0].view(1, 1, -1)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return self._encode_shared(tokens, token_mask), token_mask

    def encode_frequency_tokens(self, freq_x, freq_mask=None):
        tokens, token_mask = self.freq_moe.encode_tokens(freq_x, freq_mask=freq_mask)
        tokens = tokens + self.modality_embed[1].view(1, 1, -1)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return self._encode_shared(tokens, token_mask), token_mask

    def encode_tokens(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_tokens, time_token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
        freq_tokens, freq_token_mask = self.freq_moe.encode_tokens(
            freq_x,
            freq_mask=freq_mask,
        )
        time_tokens = time_tokens + self.modality_embed[0].view(1, 1, -1)
        freq_tokens = freq_tokens + self.modality_embed[1].view(1, 1, -1)
        tokens = torch.cat([time_tokens, freq_tokens], dim=1)
        token_mask = torch.cat([time_token_mask, freq_token_mask], dim=1)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return self._encode_shared(tokens, token_mask), token_mask

    def forward(self, batch):
        tokens, token_mask = self.encode_tokens(batch)
        return self._pool(tokens, token_mask).unsqueeze(1)

    def predict(self, features):
        features_flat = features.mean(dim=1)
        if self.head is None:
            return features_flat
        return self.head(features_flat)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_tokens, time_token_mask = self.encode_time_tokens(
            time_x,
            time_mask=time_mask,
        )
        freq_tokens, freq_token_mask = self.encode_frequency_tokens(
            freq_x,
            freq_mask=freq_mask,
        )
        z_time = self.predict(self._pool(time_tokens, time_token_mask).unsqueeze(1))
        z_freq = self.predict(self._pool(freq_tokens, freq_token_mask).unsqueeze(1))
        return F.normalize(z_time, dim=1), F.normalize(z_freq, dim=1)
