import torch
import torch.nn as nn
import torch.nn.functional as F

from model.time_frequency_common import TimeFrequencyFeatureMixin
from model.time_frequency_common import _flatten_channel_samples
from model.time_frequency_common import _make_frequency_encoder
from model.time_frequency_common import _make_dual_classifier
from model.time_frequency_common import _make_projector
from model.time_frequency_common import _make_transformer_encoder
from model.time_frequency_common import _mean_channel_features
from model.time_frequency_common import _single_channel_args
from model.time_frequency_tokenizers import ContinuousTimeTokenizer
from model.time_frequency_tokenizers import FFTPatchConvTokenizer
from model.time_frequency_tokenizers import FrequencyBinTokenizer
from model.time_frequency_tokenizers import PatchFFTTokenizer


class TimeFrequencyBackbone(nn.Module, TimeFrequencyFeatureMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_dim = int(args.embed_dim)
        self.projection_dim = int(args.contrastive_projection_dim)
        self.num_classes = int(args.num_classes)
        self.freq_tokenizer_name = getattr(args, "freq_tokenizer", "global_fft")
        self.use_patch_fft = self.freq_tokenizer_name == "patch_fft"
        self.use_fft_patch_conv = self.freq_tokenizer_name == "fft_patch_conv"
        self.use_model_fft = self.use_patch_fft or self.use_fft_patch_conv

        branch_args = _single_channel_args(args)
        self.time_tokenizer = ContinuousTimeTokenizer(branch_args)
        if self.use_patch_fft:
            self.freq_tokenizer = PatchFFTTokenizer(branch_args)
        elif self.use_fft_patch_conv:
            self.freq_tokenizer = FFTPatchConvTokenizer(branch_args)
        else:
            self.freq_tokenizer = FrequencyBinTokenizer(branch_args)
        time_layers = int(getattr(args, "time_transformer_layers", args.depth))
        freq_layers = int(getattr(args, "freq_transformer_layers", args.depth))
        self.time_encoder = _make_transformer_encoder(
            self.embed_dim,
            int(args.heads),
            time_layers,
            float(args.dropout),
        )
        self.freq_encoder = _make_frequency_encoder(
            args,
            self.embed_dim,
            int(args.heads),
            freq_layers,
            float(args.dropout),
            not self.use_model_fft,
        )
        self.time_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.freq_projector = _make_projector(self.embed_dim, self.projection_dim)
        self.head = _make_dual_classifier(
            self.embed_dim,
            self.num_classes,
            float(args.dropout),
        )

    def _unpack(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("timefreq expects a dict batch from pad_timefreq_collate")
        if self.use_model_fft:
            if "time_x" not in batch:
                raise KeyError(
                    "timefreq with model-side FFT tokenizer expects a batch "
                    "containing time_x/time_mask"
                )
            return (
                batch["time_x"],
                batch.get("time_mask"),
                None,
                None,
            )
        return (
            batch["time_x"],
            batch.get("time_mask"),
            batch["freq_x"],
            batch.get("freq_mask"),
        )

    def forward(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_x, time_mask, batch_size, num_channels = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        if self.use_model_fft:
            freq_feature = self.encode_patch_frequency_feature(time_x, time_mask=time_mask)
            freq_batch_size = batch_size
            freq_num_channels = num_channels
        else:
            freq_x, freq_mask, freq_batch_size, freq_num_channels = _flatten_channel_samples(
                freq_x,
                freq_mask,
            )
            freq_feature = self.encode_frequency_feature(freq_x, freq_mask=freq_mask)
        time_feature = _mean_channel_features(time_feature, batch_size, num_channels)
        freq_feature = _mean_channel_features(
            freq_feature,
            freq_batch_size,
            freq_num_channels,
        )
        return torch.cat([time_feature, freq_feature], dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))

    def cl_pretrain(self, batch):
        time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
        time_x, time_mask, _, _ = _flatten_channel_samples(
            time_x,
            time_mask,
        )
        time_feature = self.encode_time_feature(time_x, time_mask=time_mask)
        if self.use_model_fft:
            freq_feature = self.encode_patch_frequency_feature(time_x, time_mask=time_mask)
        else:
            freq_x, freq_mask, _, _ = _flatten_channel_samples(
                freq_x,
                freq_mask,
            )
            freq_feature = self.encode_frequency_feature(freq_x, freq_mask=freq_mask)
        z_time = self.time_projector(time_feature)
        z_freq = self.freq_projector(freq_feature)
        return F.normalize(z_time, dim=1), F.normalize(z_freq, dim=1)
