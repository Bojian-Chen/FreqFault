import math

import torch
import torch.nn as nn

from utils.losses import masked_mse_loss
from .model_unifault import Transformer_bkbone


def get_1d_sincos_pos_embed(embed_dim, num_patches):
    position = torch.arange(num_patches, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32)
        * -(math.log(10000.0) / embed_dim)
    )

    pe = torch.zeros(num_patches, embed_dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class MaskedAutoencoderTimeSeries(nn.Module):
    """Masked autoencoder for channel-wise time-series patches."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.encoder = Transformer_bkbone(args)
        self.mask_ratio = float(args.mask_ratio)

        if self.mask_ratio <= 0 or self.mask_ratio >= 1:
            raise ValueError("mask_ratio must be in (0, 1)")

        num_patches = self.encoder.patch_embed.num_patches
        if num_patches < 2:
            raise ValueError("MAE pretraining needs at least two patches")

        decoder_embed_dim = int(args.decoder_embed_dim)
        decoder_depth = int(args.decoder_depth)
        decoder_heads = int(args.decoder_heads)

        self.decoder_embed = nn.Linear(args.embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, decoder_embed_dim),
            requires_grad=False,
        )

        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim,
                nhead=decoder_heads,
                dim_feedforward=4 * decoder_embed_dim,
                dropout=float(args.dropout),
                activation="gelu",
                batch_first=True,
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, int(args.patch_size))

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_1d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            self.decoder_pos_embed.shape[1],
        )
        self.decoder_pos_embed.data.copy_(pos_embed)
        nn.init.normal_(self.mask_token, std=0.02)

    def random_masking(self, patches):
        batch_size, num_patches, patch_size = patches.shape
        len_keep = int(num_patches * (1 - self.mask_ratio))
        len_keep = max(1, min(len_keep, num_patches - 1))

        noise = torch.rand(batch_size, num_patches, device=patches.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        index = ids_keep.unsqueeze(-1).expand(-1, -1, patch_size)
        visible_patches = torch.gather(patches, dim=1, index=index)

        mask = torch.ones(batch_size, num_patches, device=patches.device)
        mask.scatter_(1, ids_keep, 0)

        return visible_patches, ids_keep, ids_restore, mask

    def forward_encoder(self, visible_patches, ids_keep):
        x = self.encoder.patch_embed.input_layer(visible_patches)

        pos_embed = self.encoder.pos_embed.expand(x.size(0), -1, -1)
        pos_index = ids_keep.unsqueeze(-1).expand(-1, -1, pos_embed.size(-1))
        x = x + torch.gather(pos_embed, dim=1, index=pos_index)
        x = self.encoder.pos_drop(x)

        x, _ = self.encoder.encoder(x)
        return x

    def forward_decoder(self, encoded, ids_restore):
        x = self.decoder_embed(encoded)
        num_missing = ids_restore.size(1) - x.size(1)
        mask_tokens = self.mask_token.repeat(x.size(0), num_missing, 1)

        x = torch.cat([x, mask_tokens], dim=1)
        index = ids_restore.unsqueeze(-1).expand(-1, -1, x.size(-1))
        x = torch.gather(x, dim=1, index=index)
        x = x + self.decoder_pos_embed

        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        return self.decoder_pred(x)

    def forward(self, x):
        batch_size, num_channels, _, = x.shape
        patches = self.encoder.patch_embed.patchify(x)

        visible_patches, ids_keep, ids_restore, mask = self.random_masking(patches)
        encoded = self.forward_encoder(visible_patches, ids_keep)
        pred = self.forward_decoder(encoded, ids_restore)
        loss = masked_mse_loss(pred, patches, mask)

        num_patches = self.encoder.patch_embed.num_patches
        patch_size = self.encoder.patch_embed.patch_size
        pred = pred.view(batch_size, num_channels, num_patches, patch_size)
        mask = mask.view(batch_size, num_channels, num_patches)

        return loss, pred, mask
