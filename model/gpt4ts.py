import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cli_args.gpt4ts import gpt4ts_patch_count


class _GPT4TSEmbedding(nn.Module):
    def __init__(self, patch_dim, d_model, dropout, max_tokens):
        super().__init__()
        self.value_embedding = nn.Conv1d(
            in_channels=int(patch_dim),
            out_channels=int(d_model),
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.value_embedding.weight,
            mode="fan_in",
            nonlinearity="leaky_relu",
        )

        position = torch.arange(max_tokens, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / float(d_model))
        )
        positional_embedding = torch.zeros(max_tokens, d_model)
        positional_embedding[:, 0::2] = torch.sin(position * div_term)
        positional_embedding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer(
            "positional_embedding",
            positional_embedding.unsqueeze(0),
            persistent=False,
        )
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, patches):
        tokens = self.value_embedding(patches.transpose(1, 2)).transpose(1, 2)
        tokens = tokens + self.positional_embedding[:, :tokens.shape[1]]
        return self.dropout(tokens)


class GPT4TSBackbone(nn.Module):
    """GPT4TS classification adapter following the official implementation."""

    def __init__(self, args):
        super().__init__()
        try:
            from transformers import GPT2Model
        except ImportError as exc:
            raise ImportError(
                "GPT4TS requires transformers with GPT2Model support."
            ) from exc

        self.seq_len = int(args.seq_len)
        self.num_channels = int(args.num_channels)
        self.num_classes = int(args.num_classes)
        self.patch_size = int(args.gpt4ts_patch_size)
        self.stride = int(args.gpt4ts_stride)
        self.patch_num = gpt4ts_patch_count(
            self.seq_len,
            self.patch_size,
            self.stride,
        )

        self.gpt2 = GPT2Model.from_pretrained(
            str(args.gpt4ts_hf_model),
            local_files_only=bool(args.gpt4ts_local_files_only),
        )
        self.gpt2.h = self.gpt2.h[:int(args.gpt4ts_layers)]
        self.d_model = int(self.gpt2.config.n_embd)
        self.max_tokens = int(self.gpt2.config.n_positions)
        if self.patch_num > self.max_tokens:
            raise ValueError(
                "GPT4TS produces %d tokens, exceeding GPT-2 limit %d"
                % (self.patch_num, self.max_tokens)
            )

        # Official GPT4TS trains GPT-2 LayerNorm and positional embeddings only.
        for name, parameter in self.gpt2.named_parameters():
            parameter.requires_grad = ("ln" in name or "wpe" in name)

        self.enc_embedding = _GPT4TSEmbedding(
            patch_dim=self.num_channels * self.patch_size,
            d_model=self.d_model,
            dropout=float(args.dropout),
            max_tokens=self.max_tokens,
        )
        self.feature_dim = self.d_model * self.patch_num
        self.feature_norm = nn.LayerNorm(self.feature_dim)
        self.head = (
            nn.Linear(self.feature_dim, self.num_classes)
            if self.num_classes > 0
            else None
        )

    def _patchify(self, x):
        if x.ndim != 3:
            raise ValueError(
                "GPT4TS expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        if int(x.shape[1]) != self.num_channels:
            raise ValueError(
                "GPT4TS input has %d channels, but model was built for %d"
                % (int(x.shape[1]), self.num_channels)
            )
        if int(x.shape[-1]) != self.seq_len:
            raise ValueError(
                "GPT4TS input length is %d, but model was built for %d"
                % (int(x.shape[-1]), self.seq_len)
            )

        x = F.pad(x, (0, self.stride), mode="replicate")
        patches = x.unfold(
            dimension=-1,
            size=self.patch_size,
            step=self.stride,
        )
        patches = patches.permute(0, 2, 3, 1).contiguous()
        return patches.view(
            patches.shape[0],
            patches.shape[1],
            self.patch_size * self.num_channels,
        )

    def forward(self, x):
        patches = self._patchify(x)
        tokens = self.enc_embedding(patches)
        tokens = self.gpt2(
            inputs_embeds=tokens,
            use_cache=False,
        ).last_hidden_state
        features = F.gelu(tokens).reshape(tokens.shape[0], -1)
        return self.feature_norm(features)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, x):
        return self.predict(self.forward(x))
