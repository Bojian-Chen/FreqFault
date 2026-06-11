import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FISHEREncoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_ratio,
        dropout,
        attention_dropout,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, token_mask):
        normalized = self.norm1(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~token_mask,
            need_weights=False,
        )
        tokens = tokens + self.attention_dropout(attended)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)


class ShortWindowAdaptedFISHER(nn.Module):
    """Short-window adapted-FISHER supervised baseline.

    This is not the official FISHER model. It preserves the core
    spectrogram-patch Transformer idea for 0.1-second PHMFD samples.
    """

    def __init__(self, args):
        super().__init__()
        self.num_channels = int(args.num_channels)
        self.num_classes = int(args.num_classes)
        self.window_seconds = float(args.window_seconds)
        self.stft_window_seconds = float(
            args.fisher_stft_window_seconds
        )
        self.stft_hop_seconds = float(args.fisher_stft_hop_seconds)
        self.freq_max_bins = int(args.fisher_freq_max_bins)
        self.target_time_frames = int(args.fisher_target_time_frames)
        self.patch_freq_size = int(args.fisher_patch_freq_size)
        self.patch_time_size = int(args.fisher_patch_time_size)
        self.embed_dim = int(args.fisher_embed_dim)
        self.depth = int(args.fisher_depth)

        if self.target_time_frames % self.patch_time_size != 0:
            raise ValueError(
                "fisher_patch_time_size must divide "
                "fisher_target_time_frames"
            )
        if self.freq_max_bins < self.patch_freq_size:
            raise ValueError(
                "fisher_freq_max_bins must be at least "
                "fisher_patch_freq_size"
            )
        if self.embed_dim % int(args.fisher_heads) != 0:
            raise ValueError(
                "fisher_embed_dim must be divisible by fisher_heads"
            )

        self.freq_grid_bins = int(
            math.ceil(self.freq_max_bins / self.patch_freq_size)
            * self.patch_freq_size
        )
        self.num_freq_patches = (
            self.freq_grid_bins // self.patch_freq_size
        )
        self.num_time_patches = (
            self.target_time_frames // self.patch_time_size
        )
        self.num_patches = (
            self.num_freq_patches * self.num_time_patches
        )

        self.patch_embed = nn.Conv2d(
            1,
            self.embed_dim,
            kernel_size=(self.patch_freq_size, self.patch_time_size),
            stride=(self.patch_freq_size, self.patch_time_size),
        )
        self.freq_pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.num_freq_patches,
                1,
                self.embed_dim,
            )
        )
        self.time_pos_embed = nn.Parameter(
            torch.zeros(
                1,
                1,
                self.num_time_patches,
                self.embed_dim,
            )
        )
        self.pos_dropout = nn.Dropout(float(args.fisher_dropout))
        self.encoder = nn.ModuleList(
            [
                FISHEREncoderBlock(
                    embed_dim=self.embed_dim,
                    num_heads=int(args.fisher_heads),
                    mlp_ratio=int(args.fisher_mlp_ratio),
                    dropout=float(args.fisher_dropout),
                    attention_dropout=float(
                        args.fisher_attention_dropout
                    ),
                )
                for _ in range(self.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim)
        self.head = (
            nn.Linear(self.embed_dim, self.num_classes)
            if self.num_classes > 0
            else None
        )
        self._logged_first_training_batch = False

        nn.init.trunc_normal_(self.freq_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.time_pos_embed, std=0.02)

    def _unpack(self, batch, sampling_rate):
        if isinstance(batch, dict):
            x = batch["time_x"]
            time_mask = batch.get("time_mask")
            raw_len = batch.get("raw_len")
            channel_count = batch.get("channel_count")
            if sampling_rate is None:
                sampling_rate = batch.get("sampling_rate")
        else:
            x = batch
            time_mask = None
            raw_len = None
            channel_count = None
        if x.ndim != 3:
            raise ValueError(
                "ShortWindowAdaptedFISHER expects [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        return x, time_mask, raw_len, channel_count, sampling_rate

    def _sampling_rates(
        self,
        x,
        time_mask,
        raw_len,
        sampling_rate,
    ):
        batch_size = x.size(0)
        if sampling_rate is not None:
            rates = torch.as_tensor(
                sampling_rate,
                device=x.device,
                dtype=torch.float32,
            ).reshape(-1)
            if rates.numel() == 1:
                rates = rates.expand(batch_size)
            if rates.numel() != batch_size:
                raise ValueError(
                    "sampling_rate must be scalar or contain one value "
                    "per sample"
                )
        else:
            lengths = raw_len
            if lengths is None and time_mask is not None:
                lengths = time_mask.to(dtype=torch.long).sum(dim=1)
            if lengths is None:
                lengths = torch.full(
                    (batch_size,),
                    x.size(-1),
                    device=x.device,
                    dtype=torch.long,
                )
            rates = torch.as_tensor(
                lengths,
                device=x.device,
                dtype=torch.float32,
            ).reshape(-1) / self.window_seconds
        if torch.any(rates <= 0):
            raise ValueError("sampling_rate values must be positive")
        return rates

    @staticmethod
    def _valid_lengths(x, time_mask):
        if time_mask is None:
            return torch.full(
                (x.size(0),),
                x.size(-1),
                device=x.device,
                dtype=torch.long,
            )
        return time_mask.to(device=x.device, dtype=torch.long).sum(dim=1)

    def _fit_spectrogram(self, magnitude):
        channels, freq_bins, time_frames = magnitude.shape
        freq_valid = min(freq_bins, self.freq_max_bins)
        time_valid = min(time_frames, self.target_time_frames)

        if time_frames > self.target_time_frames:
            time_start = (time_frames - self.target_time_frames) // 2
            magnitude = magnitude[
                :,
                :,
                time_start:time_start + self.target_time_frames,
            ]
        elif time_frames < self.target_time_frames:
            magnitude = F.pad(
                magnitude,
                (0, self.target_time_frames - time_frames),
            )

        magnitude = magnitude[:, :self.freq_max_bins, :]
        if freq_bins < self.freq_max_bins:
            magnitude = F.pad(
                magnitude,
                (0, 0, 0, self.freq_max_bins - freq_bins),
            )

        freq_mask = torch.zeros(
            self.freq_max_bins,
            device=magnitude.device,
            dtype=torch.bool,
        )
        freq_mask[:freq_valid] = True
        time_mask = torch.zeros(
            self.target_time_frames,
            device=magnitude.device,
            dtype=torch.bool,
        )
        time_mask[:time_valid] = True
        return magnitude, freq_mask, time_mask

    def _spectrogram_batch(
        self,
        x,
        valid_lengths,
        channel_count,
        sampling_rates,
    ):
        spectrograms = []
        freq_masks = []
        time_masks = []
        channel_masks = []
        pre_shapes = []

        for sample_id in range(x.size(0)):
            valid_len = int(valid_lengths[sample_id].item())
            valid_channels = (
                x.size(1)
                if channel_count is None
                else int(channel_count[sample_id].item())
            )
            if valid_channels > x.size(1):
                raise ValueError(
                    "channel_count=%d exceeds padded input channels=%d"
                    % (valid_channels, x.size(1))
                )
            signal = x[
                sample_id,
                :,
                :valid_len,
            ].float()

            sample_rate = float(sampling_rates[sample_id].item())
            win_length = max(
                2,
                int(self.stft_window_seconds * sample_rate),
            )
            hop_length = max(
                1,
                int(self.stft_hop_seconds * sample_rate),
            )
            if signal.size(-1) < win_length:
                signal = F.pad(
                    signal,
                    (0, win_length - signal.size(-1)),
                )
            window = torch.hann_window(
                win_length,
                device=signal.device,
                dtype=signal.dtype,
            )
            with torch.autocast(
                device_type=signal.device.type,
                enabled=False,
            ):
                stft = torch.stft(
                    signal,
                    n_fft=win_length,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=False,
                    return_complex=True,
                )
            magnitude = torch.log1p(stft.abs())[:, 1:, :]
            pre_shapes.append(tuple(magnitude.shape))
            magnitude, freq_mask, time_mask = self._fit_spectrogram(
                magnitude
            )
            spectrograms.append(magnitude)
            freq_masks.append(freq_mask)
            time_masks.append(time_mask)
            channel_mask = torch.zeros(
                x.size(1),
                device=x.device,
                dtype=torch.bool,
            )
            channel_mask[:valid_channels] = True
            channel_masks.append(channel_mask)

        return (
            torch.stack(spectrograms, dim=0),
            torch.stack(freq_masks, dim=0),
            torch.stack(time_masks, dim=0),
            torch.stack(channel_masks, dim=0),
            pre_shapes,
        )

    def _patch_token_mask(self, freq_mask, time_mask):
        freq_pad = self.freq_grid_bins - self.freq_max_bins
        if freq_pad:
            freq_mask = F.pad(freq_mask, (0, freq_pad), value=False)
        freq_patch_mask = freq_mask.unfold(
            1,
            self.patch_freq_size,
            self.patch_freq_size,
        ).any(dim=-1)
        time_patch_mask = time_mask.unfold(
            1,
            self.patch_time_size,
            self.patch_time_size,
        ).any(dim=-1)
        return (
            freq_patch_mask.unsqueeze(2)
            & time_patch_mask.unsqueeze(1)
        ).reshape(freq_mask.size(0), -1)

    def _prepare_spectrogram(self, batch, sampling_rate=None):
        (
            x,
            input_time_mask,
            raw_len,
            channel_count,
            sampling_rate,
        ) = self._unpack(batch, sampling_rate)
        sampling_rates = self._sampling_rates(
            x,
            input_time_mask,
            raw_len,
            sampling_rate,
        )
        valid_lengths = self._valid_lengths(x, input_time_mask)
        (
            spectrogram,
            freq_mask,
            stft_time_mask,
            channel_mask,
            pre_shapes,
        ) = self._spectrogram_batch(
            x,
            valid_lengths,
            channel_count,
            sampling_rates,
        )
        return (
            x,
            sampling_rates,
            spectrogram,
            freq_mask,
            stft_time_mask,
            channel_mask,
            pre_shapes,
        )

    def _encode_spectrogram(
        self,
        spectrogram,
        freq_mask,
        stft_time_mask,
        channel_mask,
    ):
        assert spectrogram.size(-2) == self.freq_max_bins
        assert spectrogram.size(-1) == self.target_time_frames

        freq_pad = self.freq_grid_bins - self.freq_max_bins
        patch_input = (
            F.pad(spectrogram, (0, 0, 0, freq_pad))
            if freq_pad
            else spectrogram
        )
        batch_size, num_channels, _, _ = patch_input.shape
        patch_input = patch_input.reshape(
            batch_size * num_channels,
            1,
            self.freq_grid_bins,
            self.target_time_frames,
        )
        tokens = self.patch_embed(patch_input)
        tokens = tokens.permute(0, 2, 3, 1).contiguous()
        tokens = tokens + self.freq_pos_embed + self.time_pos_embed
        tokens = self.pos_dropout(
            tokens.reshape(
                batch_size * num_channels,
                -1,
                self.embed_dim,
            )
        )

        token_mask = self._patch_token_mask(
            freq_mask,
            stft_time_mask,
        ).repeat_interleave(num_channels, dim=0)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        for block in self.encoder:
            tokens = block(tokens, token_mask)
        tokens = self.final_norm(tokens)
        features = (
            tokens * token_mask.unsqueeze(-1).to(dtype=tokens.dtype)
        ).sum(dim=1) / token_mask.sum(dim=1, keepdim=True).clamp_min(1)
        features = features.view(
            batch_size,
            num_channels,
            self.embed_dim,
        )
        channel_weights = channel_mask.unsqueeze(-1).to(
            dtype=features.dtype
        )
        return (features * channel_weights).sum(dim=1) / (
            channel_weights.sum(dim=1).clamp_min(1.0)
        )

    def _log_first_batch(
        self,
        x,
        sampling_rates,
        pre_shapes,
        spectrogram,
        features,
        phase,
    ):
        if not self.training or self._logged_first_training_batch:
            return

        unique_pre_shapes = sorted(set(pre_shapes))
        rates = sampling_rates.detach().cpu()
        print(
            "ShortWindowAdaptedFISHER first %s batch | "
            "input=%s sampling_rate=%s "
            "stft_before=%s stft_after=%s patches=%d feature=%s"
            % (
                phase,
                tuple(x.shape),
                (
                    "%.4g" % rates[0].item()
                    if torch.allclose(rates, rates[0])
                    else "min=%.4g max=%.4g"
                    % (rates.min().item(), rates.max().item())
                ),
                unique_pre_shapes,
                tuple(spectrogram.shape),
                self.num_patches,
                tuple(features.shape),
            )
        )
        self._logged_first_training_batch = True

    def forward(self, batch, sampling_rate=None):
        (
            x,
            sampling_rates,
            spectrogram,
            freq_mask,
            stft_time_mask,
            channel_mask,
            pre_shapes,
        ) = self._prepare_spectrogram(batch, sampling_rate=sampling_rate)
        features = self._encode_spectrogram(
            spectrogram,
            freq_mask,
            stft_time_mask,
            channel_mask,
        )
        self._log_first_batch(
            x,
            sampling_rates,
            pre_shapes,
            spectrogram,
            features,
            phase="fine-tuning",
        )
        return features

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch, sampling_rate=None):
        return self.predict(self.forward(batch, sampling_rate=sampling_rate))


class MaskedShortWindowAdaptedFISHER(nn.Module):
    """Single-channel masked spectrogram reconstruction pretraining."""

    def __init__(self, args):
        super().__init__()
        self.encoder = ShortWindowAdaptedFISHER(args)
        self.mask_ratio = float(args.mae_mask_ratio)
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mae_mask_ratio must be in (0, 1)")

        patch_dim = (
            self.encoder.patch_freq_size
            * self.encoder.patch_time_size
        )
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, self.encoder.embed_dim)
        )
        self.reconstruction_head = nn.Linear(
            self.encoder.embed_dim,
            patch_dim,
        )
        nn.init.normal_(self.mask_token, std=0.02)

    def _patch_targets(self, spectrogram):
        freq_pad = (
            self.encoder.freq_grid_bins
            - self.encoder.freq_max_bins
        )
        if freq_pad:
            spectrogram = F.pad(
                spectrogram,
                (0, 0, 0, freq_pad),
            )
        return F.unfold(
            spectrogram,
            kernel_size=(
                self.encoder.patch_freq_size,
                self.encoder.patch_time_size,
            ),
            stride=(
                self.encoder.patch_freq_size,
                self.encoder.patch_time_size,
            ),
        ).transpose(1, 2)

    def _random_mask(self, valid_mask):
        mask = torch.zeros_like(valid_mask)
        for batch_id in range(valid_mask.size(0)):
            valid_indices = torch.nonzero(
                valid_mask[batch_id],
                as_tuple=False,
            ).flatten()
            valid_count = int(valid_indices.numel())
            if valid_count <= 1:
                continue
            num_mask = int(round(valid_count * self.mask_ratio))
            num_mask = max(1, min(num_mask, valid_count - 1))
            order = torch.randperm(
                valid_count,
                device=valid_mask.device,
            )
            mask[
                batch_id,
                valid_indices[order[:num_mask]],
            ] = True
        return mask

    def forward(self, batch):
        (
            x,
            sampling_rates,
            spectrogram,
            freq_mask,
            stft_time_mask,
            channel_mask,
            pre_shapes,
        ) = self.encoder._prepare_spectrogram(batch)
        if spectrogram.size(1) != 1:
            raise ValueError(
                "FISHER MSE pretraining expects channel-flattened "
                "single-channel samples, got %d channels"
                % spectrogram.size(1)
            )

        targets = self._patch_targets(spectrogram)
        freq_pad = (
            self.encoder.freq_grid_bins
            - self.encoder.freq_max_bins
        )
        patch_input = (
            F.pad(spectrogram, (0, 0, 0, freq_pad))
            if freq_pad
            else spectrogram
        )
        tokens = self.encoder.patch_embed(patch_input)
        tokens = tokens.permute(0, 2, 3, 1).contiguous()
        tokens = (
            tokens
            + self.encoder.freq_pos_embed
            + self.encoder.time_pos_embed
        )
        tokens = tokens.reshape(
            spectrogram.size(0),
            self.encoder.num_patches,
            self.encoder.embed_dim,
        )

        token_mask = self.encoder._patch_token_mask(
            freq_mask,
            stft_time_mask,
        )
        reconstruction_mask = self._random_mask(token_mask)
        masked_tokens = torch.where(
            reconstruction_mask.unsqueeze(-1),
            self.mask_token.expand(tokens.size(0), tokens.size(1), -1),
            tokens,
        )
        masked_tokens = self.encoder.pos_dropout(masked_tokens)
        masked_tokens = masked_tokens.masked_fill(
            ~token_mask.unsqueeze(-1),
            0.0,
        )
        for block in self.encoder.encoder:
            masked_tokens = block(masked_tokens, token_mask)
        encoded = self.encoder.final_norm(masked_tokens)
        prediction = self.reconstruction_head(encoded)

        patch_loss = (prediction.float() - targets.float()).square()
        patch_loss = patch_loss.mean(dim=-1)
        loss_weights = reconstruction_mask.to(dtype=patch_loss.dtype)
        loss = (
            patch_loss * loss_weights
        ).sum() / loss_weights.sum().clamp_min(1.0)

        pooled = (
            encoded * token_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        ).sum(dim=1) / token_mask.sum(dim=1, keepdim=True).clamp_min(1)
        self.encoder._log_first_batch(
            x,
            sampling_rates,
            pre_shapes,
            spectrogram,
            pooled,
            phase="MSE pretraining",
        )
        return loss, prediction, reconstruction_mask
