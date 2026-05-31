import torch.nn as nn
import torch.nn.functional as F

from model.time_frequency_common import TimeFrequencyFeatureMixin
from model.time_frequency_common import _augment_spectrum
from model.time_frequency_common import _flatten_channel_samples
from model.time_frequency_common import _make_frequency_encoder
from model.time_frequency_common import _make_projector
from model.time_frequency_common import _make_single_classifier
from model.time_frequency_common import _masked_scale_jitter
from model.time_frequency_common import _masked_time_shift
from model.time_frequency_common import _mean_channel_features
from model.time_frequency_common import _single_channel_args
from model.time_frequency_tokenizers import FFTPatchConvTokenizer
from model.time_frequency_tokenizers import FrequencyBinTokenizer
from model.time_frequency_tokenizers import PatchFFTTokenizer


class FrequencyOnlyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.scale_std = float(args.augment_scale_std)
        self.shift_ratio = float(args.augment_shift_ratio)
        self.jitter_std = float(args.augment_jitter_std)
        self.freq_bin_dropout = float(getattr(args, "freq_bin_dropout", 0.05))
        self.freq_tokenizer_name = getattr(args, "freq_tokenizer", "global_fft")
        self.use_patch_fft = self.freq_tokenizer_name == "patch_fft"
        self.use_fft_patch_conv = self.freq_tokenizer_name == "fft_patch_conv"
        self.use_model_fft = self.use_patch_fft or self.use_fft_patch_conv

        branch_args = _single_channel_args(args)
        if self.use_patch_fft:
            self.freq_tokenizer = PatchFFTTokenizer(branch_args)
        elif self.use_fft_patch_conv:
            self.freq_tokenizer = FFTPatchConvTokenizer(branch_args)
        else:
            self.freq_tokenizer = FrequencyBinTokenizer(branch_args)
        freq_layers = int(getattr(args, "freq_transformer_layers", args.depth))
        self.freq_encoder = _make_frequency_encoder(
            args,
            self.embed_dim,
            int(args.heads),
            freq_layers,
            float(args.dropout),
            not self.use_model_fft,
        )
        self.freq_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.head = _make_single_classifier(
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("freq_only expects a dict batch from pad_frequency_collate")
        if self.use_model_fft:
            time_x = batch.get("time_x")
            if time_x is None:
                raise KeyError(
                    "freq_only with model-side FFT tokenizer expects a batch "
                    "containing time_x/time_mask"
                )
            return time_x, batch.get("time_mask")
        freq_x = batch.get("freq_x", batch.get("x"))
        if freq_x is None:
            raise KeyError("freq_only batch must contain freq_x")
        return freq_x, batch.get("freq_mask")

    def forward(self, batch):
        x, mask = self._unpack(batch)
        x, mask, batch_size, num_channels = _flatten_channel_samples(
            x,
            mask,
        )
        if self.use_model_fft:
            features = self.encode_patch_frequency_feature(x, time_mask=mask)
        else:
            features = self.encode_frequency_feature(x, freq_mask=mask)
        return _mean_channel_features(features, batch_size, num_channels)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        if self.use_model_fft:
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
            feature1 = self.encode_patch_frequency_feature(x_aug1, time_mask=mask1)
            feature2 = self.encode_patch_frequency_feature(x_aug2, time_mask=mask2)
            z1 = self.freq_projector(feature1)
            z2 = self.freq_projector(feature2)
            return F.normalize(z1, dim=1), F.normalize(z2, dim=1)

        freq_x, freq_mask = self._unpack(batch)
        x_aug1 = _augment_spectrum(
            freq_x,
            freq_mask=freq_mask,
            scale_std=self.scale_std,
            bin_dropout=self.freq_bin_dropout,
        )
        x_aug2 = _augment_spectrum(
            freq_x,
            freq_mask=freq_mask,
            scale_std=self.scale_std,
            bin_dropout=self.freq_bin_dropout,
        )
        x_aug1, mask1, _, _ = _flatten_channel_samples(
            x_aug1,
            freq_mask,
        )
        x_aug2, mask2, _, _ = _flatten_channel_samples(
            x_aug2,
            freq_mask,
        )
        feature1 = self.encode_frequency_feature(x_aug1, freq_mask=mask1)
        feature2 = self.encode_frequency_feature(x_aug2, freq_mask=mask2)
        z1 = self.freq_projector(feature1)
        z2 = self.freq_projector(feature2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)
