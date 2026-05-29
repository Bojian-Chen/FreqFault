import torch
import torch.nn as nn
import torch.nn.functional as F

from model.time_frequency_common import TimeFrequencyFeatureMixin
from model.time_frequency_common import _flatten_channel_samples
from model.time_frequency_common import _make_projector
from model.time_frequency_common import _make_single_classifier
from model.time_frequency_common import _make_transformer_encoder
from model.time_frequency_common import _masked_scale_jitter
from model.time_frequency_common import _masked_time_shift
from model.time_frequency_common import _mean_channel_features
from model.time_frequency_common import _single_channel_args
from model.time_frequency_tokenizers import ContinuousTimeTokenizer


def _make_fft_recon_head(embed_dim, output_bins):
    return nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, int(output_bins)),
    )


def _fft_magnitude_targets(time_x, time_mask, output_bins):
    if time_x.ndim != 3 or time_x.size(1) != 1:
        raise ValueError(
            "FFT reconstruction expects flattened [B*C, 1, L] input, got %s"
            % (tuple(time_x.shape),)
        )
    batch_size, _, seq_len = time_x.shape
    output_bins = int(output_bins)
    if time_mask is None:
        valid_lengths = torch.full(
            (batch_size,),
            seq_len,
            device=time_x.device,
            dtype=torch.long,
        )
    else:
        valid_lengths = time_mask.to(device=time_x.device, dtype=torch.bool).sum(dim=1)
        valid_lengths = valid_lengths.to(dtype=torch.long).clamp_min(1)

    target = time_x.new_zeros(batch_size, output_bins)
    valid_mask = torch.zeros(
        batch_size,
        output_bins,
        device=time_x.device,
        dtype=torch.bool,
    )
    for batch_id, valid_len_tensor in enumerate(valid_lengths):
        valid_len = int(valid_len_tensor.item())
        # Per-sample valid lengths may differ, so rFFT targets are padded/truncated.
        fft_mag = (
            torch.fft.rfft(time_x[batch_id, 0, :valid_len].float(), dim=-1).abs()
            / float(valid_len)
        )
        fft_mag = torch.log1p(fft_mag)
        copy_len = min(int(fft_mag.numel()), output_bins)
        if copy_len <= 0:
            continue
        target[batch_id, :copy_len] = fft_mag[:copy_len].to(dtype=target.dtype)
        valid_mask[batch_id, :copy_len] = True
    return target, valid_mask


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
        x_aug1, mask1, _, _ = _flatten_channel_samples(
            x_aug1,
            time_mask,
        )
        x_aug2, mask2, _, _ = _flatten_channel_samples(
            x_aug2,
            time_mask,
        )
        feature1 = self.encode_time_feature(x_aug1, time_mask=mask1)
        feature2 = self.encode_time_feature(x_aug2, time_mask=mask2)
        z1 = self.time_projector(feature1)
        z2 = self.time_projector(feature2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)


class TimeFFTReconstructionBackbone(TimeOnlyBackbone):
    """Time-only pretraining head that reconstructs raw rFFT magnitudes."""

    def __init__(self, args):
        super().__init__(args)
        self.fft_recon_bins = int(args.time_fft_recon_bins)
        if self.fft_recon_bins <= 0:
            raise ValueError("time_fft_recon_bins must be > 0")
        self.fft_recon_head = _make_fft_recon_head(
            self.embed_dim,
            self.fft_recon_bins,
        )

    def fft_recon_pretrain(self, batch):
        time_x, time_mask = self._unpack(batch)
        time_x, time_mask, _, _ = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        pred_fft_mag = self.fft_recon_head(time_feature)
        target_fft_mag, fft_valid_mask = _fft_magnitude_targets(
            time_x,
            time_mask,
            self.fft_recon_bins,
        )
        target_fft_mag = target_fft_mag.to(dtype=pred_fft_mag.dtype)
        loss = F.smooth_l1_loss(
            pred_fft_mag,
            target_fft_mag,
            reduction="none",
        )
        loss = (
            loss * fft_valid_mask.to(dtype=loss.dtype)
        ).sum() / fft_valid_mask.sum().clamp_min(1).to(dtype=loss.dtype)
        return {
            "loss": loss,
            "fft_recon_loss": loss,
            "pred_fft_mag": pred_fft_mag,
            "target_fft_mag": target_fft_mag,
        }
