import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.losses import masked_mse_loss
from .model_unifault import Transformer_bkbone
from .stft_vit import STFTBandViT
from .stft_vit import _parse_band_edges
from .stft_vit import _flatten_stft_channels
from .stft_vit import _single_channel_args as _single_channel_stft_args
from .time_frequency_common import _flatten_channel_samples
from .time_frequency_common import _make_transformer_encoder
from .time_frequency_common import _single_channel_args as _single_channel_timefreq_args
from .time_frequency_tokenizers import ContinuousTimeTokenizer
from .time_frequency_tokenizers import FFTPatchConvTokenizer
from .time_frequency_tokenizers import FrequencyBinTokenizer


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
        self.mask_ratio = float(args.mae_mask_ratio)

        if self.mask_ratio <= 0 or self.mask_ratio >= 1:
            raise ValueError("mae_mask_ratio must be in (0, 1)")

        num_patches = self.encoder.patch_embed.num_patches
        if num_patches < 2:
            raise ValueError("MAE pretraining needs at least two patches")

        decoder_embed_dim = int(args.mae_decoder_embed_dim)
        decoder_depth = int(args.mae_decoder_depth)
        decoder_heads = int(args.mae_decoder_heads)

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
        self.decoder_pred = nn.Linear(decoder_embed_dim, int(args.unifault_patch_size))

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


def _safe_key_padding_mask(valid_mask):
    key_padding_mask = ~valid_mask
    empty_rows = valid_mask.sum(dim=1) == 0
    if empty_rows.any() and key_padding_mask.size(1) > 0:
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[empty_rows, 0] = False
    return key_padding_mask


def _random_mask_valid(valid_mask, mask_ratio):
    batch_size, num_tokens = valid_mask.shape
    keep_lists = []
    mask = torch.zeros(
        batch_size,
        num_tokens,
        device=valid_mask.device,
        dtype=torch.bool,
    )
    max_keep = 1

    for batch_id in range(batch_size):
        valid_indices = torch.nonzero(valid_mask[batch_id], as_tuple=False).flatten()
        valid_count = int(valid_indices.numel())
        if valid_count == 0:
            keep = valid_indices
        elif valid_count == 1:
            keep = valid_indices
        else:
            len_keep = int(valid_count * (1.0 - float(mask_ratio)))
            len_keep = max(1, min(len_keep, valid_count - 1))
            order = torch.randperm(valid_count, device=valid_mask.device)
            shuffled = valid_indices[order]
            keep = shuffled[:len_keep]
            mask[batch_id, shuffled[len_keep:]] = True
        keep_lists.append(keep)
        max_keep = max(max_keep, int(keep.numel()))

    keep_indices = torch.zeros(
        batch_size,
        max_keep,
        device=valid_mask.device,
        dtype=torch.long,
    )
    keep_mask = torch.zeros(
        batch_size,
        max_keep,
        device=valid_mask.device,
        dtype=torch.bool,
    )
    for batch_id, keep in enumerate(keep_lists):
        keep_count = int(keep.numel())
        if keep_count > 0:
            keep_indices[batch_id, :keep_count] = keep
            keep_mask[batch_id, :keep_count] = True

    return keep_indices, keep_mask, mask


def _gather_tokens(tokens, indices, index_mask):
    gathered = torch.gather(
        tokens,
        dim=1,
        index=indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)),
    )
    return gathered.masked_fill(~index_mask.unsqueeze(-1), 0.0)


def _scatter_visible(mask_token, visible_tokens, keep_indices, keep_mask, num_tokens):
    batch_size, _, embed_dim = visible_tokens.shape
    full_tokens = mask_token.expand(batch_size, num_tokens, embed_dim).clone()
    for batch_id in range(batch_size):
        valid = keep_mask[batch_id]
        if valid.any():
            full_tokens[batch_id, keep_indices[batch_id, valid]] = visible_tokens[batch_id, valid]
    return full_tokens


def _index_pos_embed(batch_size, num_tokens, embed_dim, device, dtype):
    return get_1d_sincos_pos_embed(embed_dim, num_tokens).to(
        device=device,
        dtype=dtype,
    ).expand(batch_size, -1, -1)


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


def _stft_pos_embed(freq_centers, time_centers, embed_dim, max_freq_hz, window_seconds):
    freq_values = torch.log1p(freq_centers.clamp_min(0.0)) / math.log1p(max(max_freq_hz, 1.0))
    time_values = time_centers / max(float(window_seconds), 1e-6)
    freq_pos = _sincos_from_values(freq_values, embed_dim).view(
        freq_centers.shape[0],
        freq_centers.shape[1],
        embed_dim,
    )
    time_pos = _sincos_from_values(time_values, embed_dim).view(
        time_centers.shape[0],
        time_centers.shape[1],
        embed_dim,
    )
    return freq_pos + time_pos


def _masked_mse_sum_count(pred, target, mask):
    loss = (pred.float() - target.float()) ** 2
    loss = loss.mean(dim=-1)
    mask = mask.float()
    return (loss * mask).sum(), mask.sum()


def _compatible_num_heads(embed_dim, requested_heads):
    requested_heads = int(requested_heads)
    if requested_heads > 0 and embed_dim % requested_heads == 0:
        return requested_heads
    for heads in range(min(max(requested_heads, 1), embed_dim), 0, -1):
        if embed_dim % heads == 0:
            return heads
    return 1


class _SequenceMAEDecoder(nn.Module):
    def __init__(self, input_dim, target_dim, args):
        super().__init__()
        decoder_embed_dim = int(args.mae_decoder_embed_dim)
        decoder_depth = int(args.mae_decoder_depth)
        decoder_heads = int(args.mae_decoder_heads)

        self.decoder_embed = nn.Linear(input_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim,
                nhead=_compatible_num_heads(decoder_embed_dim, decoder_heads),
                dim_feedforward=4 * decoder_embed_dim,
                dropout=float(args.dropout),
                activation="gelu",
                batch_first=True,
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, target_dim)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, encoded, keep_indices, keep_mask, token_valid_mask, pos_embed):
        visible = self.decoder_embed(encoded)
        x = _scatter_visible(
            self.mask_token,
            visible,
            keep_indices,
            keep_mask,
            token_valid_mask.size(1),
        )
        x = x + pos_embed
        key_padding_mask = _safe_key_padding_mask(token_valid_mask)
        for block in self.decoder_blocks:
            x = block(x, src_key_padding_mask=key_padding_mask)
        x = self.decoder_norm(x)
        return self.decoder_pred(x)


class MaskedAutoencoderTimeOnly(nn.Module):
    """MAE over continuous time patch tokens."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.mask_ratio = float(args.mae_mask_ratio)
        if self.mask_ratio <= 0 or self.mask_ratio >= 1:
            raise ValueError("mae_mask_ratio must be in (0, 1)")

        branch_args = _single_channel_timefreq_args(args)
        self.time_tokenizer = ContinuousTimeTokenizer(branch_args)
        time_layers = int(getattr(args, "time_transformer_layers", args.depth))
        self.time_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            time_layers,
            float(args.dropout),
        )
        self.decoder = _SequenceMAEDecoder(self.embed_dim, self.embed_dim, args)

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("time_only MAE expects a dict batch from pad_time_collate")
        return batch["time_x"], batch.get("time_mask")

    def _target_tokens(self, time_x, time_mask):
        was_training = self.time_tokenizer.training
        self.time_tokenizer.eval()
        with torch.no_grad():
            target, token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
        self.time_tokenizer.train(was_training)
        if token_mask is None:
            token_mask = torch.ones(
                target.size(0),
                target.size(1),
                device=target.device,
                dtype=torch.bool,
            )
        return target.detach(), token_mask

    def forward(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, _, _ = _flatten_channel_samples(time_x, time_mask)
        source_tokens, token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
        if token_mask is None:
            token_mask = torch.ones(
                source_tokens.size(0),
                source_tokens.size(1),
                device=source_tokens.device,
                dtype=torch.bool,
            )
        target_tokens, _ = self._target_tokens(time_x, time_mask)

        keep_indices, keep_mask, mask = _random_mask_valid(token_mask, self.mask_ratio)
        visible_tokens = _gather_tokens(source_tokens, keep_indices, keep_mask)
        encoded = self.time_encoder(
            visible_tokens,
            src_key_padding_mask=_safe_key_padding_mask(keep_mask),
        )
        pos_embed = _index_pos_embed(
            source_tokens.size(0),
            source_tokens.size(1),
            int(self.args.mae_decoder_embed_dim),
            source_tokens.device,
            source_tokens.dtype,
        )
        pred = self.decoder(encoded, keep_indices, keep_mask, token_mask, pos_embed)
        loss = masked_mse_loss(pred, target_tokens, mask)
        return loss, pred, mask


class MaskedAutoencoderFrequencyOnly(nn.Module):
    """MAE over non-DC FFT bin tokens or fixed-bin FFT patches."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.num_channels = 1
        self.mask_ratio = float(args.mae_mask_ratio)
        if self.mask_ratio <= 0 or self.mask_ratio >= 1:
            raise ValueError("mae_mask_ratio must be in (0, 1)")

        branch_args = _single_channel_timefreq_args(args)
        self.use_fft_patch_conv = (
            getattr(args, "freq_tokenizer", "global_fft") == "fft_patch_conv"
        )
        if self.use_fft_patch_conv:
            self.freq_tokenizer = FFTPatchConvTokenizer(branch_args)
            decoder_target_dim = self.freq_tokenizer.patch_size
        else:
            self.freq_tokenizer = FrequencyBinTokenizer(branch_args)
            decoder_target_dim = self.num_channels
        freq_layers = int(getattr(args, "freq_transformer_layers", args.depth))
        self.freq_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            freq_layers,
            float(args.dropout),
        )
        self.decoder = _SequenceMAEDecoder(self.embed_dim, decoder_target_dim, args)

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("freq_only MAE expects a dict batch from pad_frequency_collate")
        if self.use_fft_patch_conv:
            time_x = batch.get("time_x")
            if time_x is None:
                raise KeyError(
                    "freq_only MAE with --freq_tokenizer fft_patch_conv expects "
                    "a batch containing time_x/time_mask"
                )
            return time_x, batch.get("time_mask")
        freq_x = batch.get("freq_x", batch.get("x"))
        if freq_x is None:
            raise KeyError("freq_only MAE batch must contain freq_x")
        return freq_x, batch.get("freq_mask")

    def _forward_fft_patch_conv(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, _, _ = _flatten_channel_samples(time_x, time_mask)
        source_tokens, token_mask = self.freq_tokenizer(time_x, time_mask=time_mask)
        target, _, bin_patch_mask = self.freq_tokenizer.spectrum_patches(
            time_x,
            time_mask=time_mask,
        )
        target = target.detach()

        keep_indices, keep_mask, mask = _random_mask_valid(token_mask, self.mask_ratio)
        visible_tokens = _gather_tokens(source_tokens, keep_indices, keep_mask)
        encoded = self.freq_encoder(
            visible_tokens,
            src_key_padding_mask=_safe_key_padding_mask(keep_mask),
        )
        pos_embed = _index_pos_embed(
            source_tokens.size(0),
            source_tokens.size(1),
            int(self.args.mae_decoder_embed_dim),
            source_tokens.device,
            source_tokens.dtype,
        )
        pred = self.decoder(encoded, keep_indices, keep_mask, token_mask, pos_embed)

        weights = mask.unsqueeze(-1).to(dtype=pred.dtype)
        weights = weights * bin_patch_mask.to(device=pred.device, dtype=pred.dtype)
        loss = ((pred.float() - target.float()) ** 2 * weights.float()).sum()
        loss = loss / weights.sum().clamp_min(1.0).float()
        return loss, pred, mask

    def forward(self, batch):
        if self.use_fft_patch_conv:
            return self._forward_fft_patch_conv(batch)

        freq_x, freq_mask = self._unpack(batch)
        freq_x, freq_mask, _, _ = _flatten_channel_samples(freq_x, freq_mask)
        source_tokens, token_mask = self.freq_tokenizer(freq_x, freq_mask=freq_mask)
        target = freq_x.transpose(1, 2).detach()

        keep_indices, keep_mask, mask = _random_mask_valid(token_mask, self.mask_ratio)
        visible_tokens = _gather_tokens(source_tokens, keep_indices, keep_mask)
        encoded = self.freq_encoder(
            visible_tokens,
            src_key_padding_mask=_safe_key_padding_mask(keep_mask),
        )
        pos_embed = _index_pos_embed(
            source_tokens.size(0),
            source_tokens.size(1),
            int(self.args.mae_decoder_embed_dim),
            source_tokens.device,
            source_tokens.dtype,
        )
        pred = self.decoder(encoded, keep_indices, keep_mask, token_mask, pos_embed)
        loss = masked_mse_loss(pred, target, mask)
        return loss, pred, mask


class MaskedAutoencoderSTFTViT(nn.Module):
    """MAE over valid STFT patches inside each frequency band."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.num_channels = 1
        self.mask_ratio = float(args.mae_mask_ratio)
        if self.mask_ratio <= 0 or self.mask_ratio >= 1:
            raise ValueError("mae_mask_ratio must be in (0, 1)")

        self.band_edges_hz = _parse_band_edges(
            getattr(args, "stft_band_edges_hz", "0,1000,2000,4000,8000,12000")
        )
        if len(self.band_edges_hz) < 2:
            raise ValueError("stft_band_edges_hz must contain at least two values")
        self.num_bands = len(self.band_edges_hz) - 1
        self.patch_dim = (
            self.num_channels *
            int(args.stft_patch_freq_bins) *
            int(args.stft_patch_time_frames)
        )
        branch_args = _single_channel_stft_args(args)
        self.band_encoders = nn.ModuleList([
            STFTBandViT(branch_args, self.band_edges_hz)
            for _ in range(self.num_bands)
        ])
        self.decoders = nn.ModuleList([
            _SequenceMAEDecoder(self.embed_dim, self.patch_dim, args)
            for _ in range(self.num_bands)
        ])

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("stft_vit MAE expects a dict batch from pad_stft_collate")
        return (
            batch["stft_x"],
            batch["stft_bin_mask"],
            batch["stft_band_mask"],
            batch["stft_freqs"],
        )

    def forward(self, batch):
        stft_x, stft_bin_mask, stft_band_mask, stft_freqs = self._unpack(batch)
        stft_x, stft_bin_mask, stft_band_mask, stft_freqs, _, _ = _flatten_stft_channels(
            stft_x,
            stft_bin_mask,
            stft_band_mask,
            stft_freqs,
        )
        loss_sum = stft_x.new_tensor(0.0)
        mask_count = stft_x.new_tensor(0.0)
        preds = []
        masks = []

        for band_id, (encoder, decoder) in enumerate(zip(self.band_encoders, self.decoders)):
            patches, patch_mask, freq_centers, time_centers = encoder._patchify(
                stft_x[:, band_id],
                stft_bin_mask[:, band_id],
                stft_freqs[:, band_id],
            )
            valid_band = stft_band_mask[:, band_id].to(device=stft_x.device, dtype=torch.bool)
            token_mask = patch_mask & valid_band.unsqueeze(1)
            target = patches.detach()

            patch_tokens = encoder.patch_proj(patches)
            patch_tokens = patch_tokens + encoder._pos_embed(freq_centers, time_centers)
            patch_tokens = encoder.pos_drop(patch_tokens)
            patch_tokens = patch_tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)

            keep_indices, keep_mask, mask = _random_mask_valid(token_mask, self.mask_ratio)
            visible_tokens = _gather_tokens(patch_tokens, keep_indices, keep_mask)
            encoded = encoder.encoder(
                visible_tokens,
                src_key_padding_mask=_safe_key_padding_mask(keep_mask),
            )
            pos_embed = _stft_pos_embed(
                freq_centers,
                time_centers,
                int(self.args.mae_decoder_embed_dim),
                max(float(self.band_edges_hz[-1]), 1.0),
                float(self.args.window_seconds),
            )
            pred = decoder(encoded, keep_indices, keep_mask, token_mask, pos_embed)
            band_loss_sum, band_count = _masked_mse_sum_count(pred, target, mask)
            loss_sum = loss_sum + band_loss_sum
            mask_count = mask_count + band_count
            preds.append(pred)
            masks.append(mask)

        loss = loss_sum / mask_count.clamp_min(1.0)
        return loss, torch.stack(preds, dim=1), torch.stack(masks, dim=1)
