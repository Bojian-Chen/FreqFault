import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_from_values(values, embed_dim):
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


class LightweightFrequencyExpert(nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()
        self.score = nn.Linear(embed_dim, 1)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embed_dim, embed_dim),
        )

    def forward(self, tokens, valid):
        empty_rows = valid.sum(dim=1) == 0
        scores = self.score(tokens).squeeze(-1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        scores = scores.masked_fill(empty_rows.unsqueeze(1), 0.0)

        weights = torch.softmax(scores, dim=1)
        weights = weights * valid.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)

        pooled = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)
        pooled = pooled.masked_fill(empty_rows.unsqueeze(-1), 0.0)
        return pooled + self.mlp(self.norm(pooled))


class FrequencyMoEBackbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.num_channels = int(args.num_channels)
        self.embed_dim = int(args.embed_dim)
        self.num_classes = int(args.num_classes)
        self.patch_size = int(args.patch_size)
        self.window_seconds = float(args.window_seconds)
        self.num_experts = int(args.num_experts)
        self.expert_overlap_ratio = float(args.expert_overlap_ratio)
        self.expert_encoder = getattr(args, "expert_encoder", "pool_mlp")
        self.expert_relation = args.expert_relation
        self.freq_pos_encoding = args.freq_pos_encoding

        if self.patch_size <= 0:
            raise ValueError("patch_size must be > 0")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be > 0")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self.input_layer = nn.Linear(self.patch_size, self.embed_dim)
        self.pos_drop = nn.Dropout(p=float(args.dropout))
        self.transformer_heads = _compatible_num_heads(self.embed_dim, int(args.heads))
        encoder_layer_kwargs = dict(
            d_model=self.embed_dim,
            nhead=self.transformer_heads,
            dim_feedforward=4 * self.embed_dim,
            dropout=float(args.dropout),
            activation="gelu",
            batch_first=True,
        )
        if self.expert_encoder == "transformer":
            self.experts = nn.ModuleList([
                nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(**encoder_layer_kwargs),
                    num_layers=max(1, int(args.depth) // 2),
                    norm=nn.LayerNorm(self.embed_dim),
                )
                for _ in range(self.num_experts)
            ])
        elif self.expert_encoder == "pool_mlp":
            self.experts = nn.ModuleList([
                LightweightFrequencyExpert(self.embed_dim, dropout=float(args.dropout))
                for _ in range(self.num_experts)
            ])
        else:
            raise ValueError("Unsupported expert_encoder: %s" % self.expert_encoder)

        self.global_encoder = None
        if self.expert_relation == "global_attention":
            self.global_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(**encoder_layer_kwargs),
                num_layers=1,
                norm=nn.LayerNorm(self.embed_dim),
            )

        self.relation_encoder = None
        if self.expert_relation in ["expert_attention", "graph_attention"]:
            self.relation_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(**encoder_layer_kwargs),
                num_layers=1,
                norm=nn.LayerNorm(self.embed_dim),
            )
        self.head = (
            nn.Linear(self.embed_dim, self.num_classes)
            if self.num_classes > 0 else None
        )

    def _patchify(self, x, freq_mask):
        if x.ndim != 3:
            raise ValueError("Expected input shape [B, C, F], got %s" % (tuple(x.shape),))
        batch_size, num_channels, freq_len = x.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Input channels is %d, but model was built for %d"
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

        pad_len = (-freq_len) % self.patch_size
        if pad_len:
            x = F.pad(x, (0, pad_len))
            freq_mask = F.pad(freq_mask, (0, pad_len), value=False)

        patches = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_size)
        patch_mask = freq_mask.unfold(
            dimension=-1,
            size=self.patch_size,
            step=self.patch_size,
        ).any(dim=-1)
        tokens = self.input_layer(patches).mean(dim=1)
        return tokens, patch_mask

    def _patch_frequencies(self, num_patches, device, dtype):
        centers = (
            torch.arange(num_patches, device=device, dtype=dtype) * self.patch_size
            + (self.patch_size - 1) * 0.5
        )
        return centers / self.window_seconds

    def _pos_embed(self, freqs, dtype):
        if self.freq_pos_encoding == "none":
            return torch.zeros(
                freqs.numel(),
                self.embed_dim,
                device=freqs.device,
                dtype=dtype,
            )

        freqs = freqs.to(dtype=dtype)
        max_value = freqs.max().clamp_min(1.0)
        if self.freq_pos_encoding == "log_sincos":
            values = torch.log1p(freqs) / torch.log1p(max_value)
        else:
            values = freqs / max_value
        values = values * max(1, freqs.numel() - 1)
        return _sincos_from_values(values, self.embed_dim)

    def _expert_ranges(self, freqs):
        max_freq = freqs.max().item()
        base_width = max_freq / float(self.num_experts)
        overlap = base_width * self.expert_overlap_ratio
        ranges = []
        for expert_id in range(self.num_experts):
            start = max(0.0, expert_id * base_width - overlap)
            end = max_freq if expert_id == self.num_experts - 1 else (
                (expert_id + 1) * base_width + overlap
            )
            ranges.append((start, end))
        return ranges

    def _encode_expert(self, expert, tokens, patch_mask, expert_patch_mask):
        selected = torch.nonzero(expert_patch_mask, as_tuple=False).flatten()
        if selected.numel() == 0:
            batch_size = tokens.size(0)
            return tokens.new_zeros(batch_size, self.embed_dim), torch.zeros(
                batch_size,
                device=tokens.device,
                dtype=torch.bool,
            )

        expert_tokens = tokens[:, selected, :]
        valid = patch_mask[:, selected]
        if self.expert_encoder == "pool_mlp":
            pooled = expert(expert_tokens, valid)
            return pooled, valid.sum(dim=1) > 0

        key_padding_mask = ~valid
        empty_rows = valid.sum(dim=1) == 0
        if empty_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False

        encoded = expert(expert_tokens, src_key_padding_mask=key_padding_mask)
        weights = valid.to(dtype=encoded.dtype).unsqueeze(-1)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled.masked_fill(empty_rows.unsqueeze(-1), 0.0)
        return pooled, ~empty_rows

    def _relation_mask(self, device):
        if self.expert_relation != "graph_attention":
            return None
        ids = torch.arange(self.num_experts, device=device)
        return (ids.unsqueeze(0) - ids.unsqueeze(1)).abs() > 1

    def encode_tokens(self, x, freq_mask=None):
        tokens, patch_mask = self._patchify(x, freq_mask)
        freqs = self._patch_frequencies(
            tokens.size(1),
            device=tokens.device,
            dtype=tokens.dtype,
        )
        tokens = tokens + self._pos_embed(freqs, tokens.dtype).unsqueeze(0)
        tokens = self.pos_drop(tokens)
        tokens = tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)

        if self.expert_relation == "global_attention":
            key_padding_mask = ~patch_mask
            tokens = self.global_encoder(tokens, src_key_padding_mask=key_padding_mask)
            tokens = tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)

        expert_tokens = []
        expert_valids = []
        for expert, (start, end) in zip(self.experts, self._expert_ranges(freqs)):
            expert_patch_mask = (freqs >= start) & (freqs <= end)
            pooled, valid = self._encode_expert(
                expert,
                tokens,
                patch_mask,
                expert_patch_mask,
            )
            expert_tokens.append(pooled)
            expert_valids.append(valid)

        expert_tokens = torch.stack(expert_tokens, dim=1)
        expert_valid = torch.stack(expert_valids, dim=1)

        if self.expert_relation in ["expert_attention", "graph_attention"]:
            key_padding_mask = ~expert_valid
            empty_rows = expert_valid.sum(dim=1) == 0
            if empty_rows.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[empty_rows, 0] = False
            expert_tokens = self.relation_encoder(
                expert_tokens,
                mask=self._relation_mask(expert_tokens.device),
                src_key_padding_mask=key_padding_mask,
            )
            expert_tokens = expert_tokens.masked_fill(~expert_valid.unsqueeze(-1), 0.0)

        return expert_tokens, expert_valid

    def forward(self, x, freq_mask=None):
        expert_tokens, expert_valid = self.encode_tokens(x, freq_mask=freq_mask)
        weights = expert_valid.to(dtype=expert_tokens.dtype).unsqueeze(-1)
        features = (expert_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return features.unsqueeze(1)

    def predict(self, features):
        features_flat = features.mean(dim=1)
        if self.head is None:
            return features_flat
        return self.head(features_flat)

    def classify(self, x, freq_mask=None):
        return self.predict(self.forward(x, freq_mask=freq_mask))

    def _augment_spectrum(self, x, freq_mask=None):
        scale = torch.normal(
            mean=1.0,
            std=0.1,
            size=(x.size(0), x.size(1), 1),
            device=x.device,
            dtype=x.dtype,
        )
        x_aug = x * scale
        if x.size(-1) > 1:
            drop = torch.rand(
                x.size(0),
                1,
                x.size(-1),
                device=x.device,
                dtype=x.dtype,
            ) < 0.05
            x_aug = x_aug.masked_fill(drop, 0.0)
        if freq_mask is not None:
            x_aug = x_aug.masked_fill(~freq_mask.unsqueeze(1).to(x.device), 0.0)
        return x_aug

    def cl_pretrain(self, x, freq_mask=None):
        x_aug1 = self._augment_spectrum(x, freq_mask=freq_mask)
        x_aug2 = self._augment_spectrum(x, freq_mask=freq_mask)
        z1 = self.predict(self.forward(x_aug1, freq_mask=freq_mask))
        z2 = self.predict(self.forward(x_aug2, freq_mask=freq_mask))
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)
