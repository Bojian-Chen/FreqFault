import torch
import torch.nn as nn
import torch.nn.functional as F


class OfficialFISHERBackbone(nn.Module):
    """Adapter for jianganbai/FISHER checkpoints.

    The official model consumes normalized log-STFT tensors shaped
    [B, 1, time, freq]. PHMFD loaders provide raw time series, so this
    adapter keeps STFT preprocessing inside the model and returns one
    fixed-width feature per sample.
    """

    def __init__(self, args):
        super().__init__()
        self.window_seconds = float(args.window_seconds)
        self.stft_window_seconds = float(args.fisher_stft_window_seconds)
        self.stft_hop_seconds = float(args.fisher_stft_hop_seconds)
        self.max_time_frames = int(args.fisher_max_time_frames)
        self.spec_mean = float(args.fisher_spec_mean)
        self.spec_std = float(args.fisher_spec_std)
        self.num_classes = int(args.num_classes)

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 for FISHER")
        if self.stft_window_seconds <= 0:
            raise ValueError("fisher_stft_window_seconds must be > 0")
        if self.stft_hop_seconds <= 0:
            raise ValueError("fisher_stft_hop_seconds must be > 0")
        if self.max_time_frames <= 0:
            raise ValueError("fisher_max_time_frames must be > 0")
        if self.spec_std <= 0:
            raise ValueError("fisher_spec_std must be > 0")

        self.backbone = self._load_backbone(args)
        self.feature_dim = int(self._model_config_value("embed_dim"))
        self.head = (
            nn.Linear(self.feature_dim, self.num_classes)
            if self.num_classes > 0
            else None
        )

        if bool(getattr(args, "fisher_freeze_backbone", True)):
            self.freeze_backbone = True
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()
        else:
            self.freeze_backbone = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _load_backbone(self, args):
        hf_model = str(getattr(args, "fisher_hf_model", "")).strip()
        if not hf_model:
            raise ValueError("fisher_hf_model must not be empty for FISHER")
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required for FISHER Hugging Face loading"
            ) from exc
        try:
            return AutoModel.from_pretrained(
                hf_model,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load official FISHER from Hugging Face. Install "
                "optional dependencies such as timm, einops, and safetensors, "
                "and ensure transformers supports trust_remote_code."
            ) from exc

    def _model_config_value(self, name):
        for owner in [
            getattr(self.backbone, "cfg", None),
            getattr(getattr(self.backbone, "model", None), "cfg", None),
            getattr(self.backbone, "config", None),
        ]:
            if owner is not None and hasattr(owner, name):
                return getattr(owner, name)
        raise AttributeError("Official FISHER model config has no %s" % name)

    def _unpack(self, batch):
        if isinstance(batch, dict):
            x = batch["time_x"]
            time_mask = batch.get("time_mask")
            raw_len = batch.get("raw_len")
            channel_count = batch.get("channel_count")
        else:
            x = batch
            time_mask = None
            raw_len = None
            channel_count = None
        if x.ndim != 3:
            raise ValueError("FISHER expects [B, C, L], got %s" % (tuple(x.shape),))
        return x, time_mask, raw_len, channel_count

    def _valid_lengths(self, x, time_mask):
        if time_mask is None:
            return torch.full(
                (x.size(0),),
                x.size(-1),
                dtype=torch.long,
                device=x.device,
            )
        return time_mask.to(device=x.device, dtype=torch.long).sum(dim=1)

    def _sampling_rates(self, x, valid_lengths, raw_len):
        if raw_len is not None:
            lengths = torch.as_tensor(
                raw_len,
                device=x.device,
                dtype=torch.float32,
            ).reshape(-1)
        else:
            lengths = valid_lengths.to(dtype=torch.float32)
        if lengths.numel() == 1:
            lengths = lengths.expand(x.size(0))
        if lengths.numel() != x.size(0):
            raise ValueError("raw_len must contain one value per sample")
        rates = lengths / self.window_seconds
        if torch.any(rates <= 0):
            raise ValueError("FISHER inferred non-positive sampling rate")
        return rates

    def _channel_features(self, signal, sample_rate):
        sample_rate = float(sample_rate)
        win_length = max(2, int(self.stft_window_seconds * sample_rate))
        hop_length = max(1, int(self.stft_hop_seconds * sample_rate))
        patch_size = int(self._model_config_value("modalities").image.patch_size)
        band_width = int(self._model_config_value("band_width"))
        max_bands = int(self._model_config_value("max_band_per_sample"))

        if signal.size(-1) < win_length:
            signal = F.pad(signal, (0, win_length - signal.size(-1)))
        signal = signal - signal.mean(dim=-1, keepdim=True)
        window = torch.hann_window(
            win_length,
            device=signal.device,
            dtype=signal.dtype,
        )
        with torch.autocast(device_type=signal.device.type, enabled=False):
            stft = torch.stft(
                signal.float(),
                n_fft=win_length,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=False,
                return_complex=True,
            )
            spec = torch.log(stft.abs() + 1e-10).transpose(-2, -1)
        spec = (spec - self.spec_mean) / (self.spec_std * 2.0)
        spec = spec[:, : self.max_time_frames, :]

        if spec.size(-2) < patch_size:
            spec = F.pad(spec, (0, 0, 0, patch_size - spec.size(-2)))
        if spec.size(-1) < band_width:
            spec = F.pad(spec, (0, band_width - spec.size(-1)))

        max_freq_bins = band_width * max_bands
        if spec.size(-1) > max_freq_bins:
            spec = spec[:, :, :max_freq_bins]

        num_bands = max(1, spec.size(-1) // band_width)
        spec = spec[:, :, : num_bands * band_width]
        features = self.backbone.extract_features(spec.unsqueeze(1))
        return features.reshape(signal.size(0), num_bands, self.feature_dim).mean(dim=1)

    def forward(self, batch):
        x, time_mask, raw_len, channel_count = self._unpack(batch)
        valid_lengths = self._valid_lengths(x, time_mask)
        sampling_rates = self._sampling_rates(x, valid_lengths, raw_len)
        sample_features = []
        for sample_id in range(x.size(0)):
            valid_len = int(valid_lengths[sample_id].item())
            valid_channels = (
                x.size(1)
                if channel_count is None
                else int(channel_count[sample_id].item())
            )
            signal = x[sample_id, :valid_channels, :valid_len]
            channel_features = self._channel_features(
                signal,
                sampling_rates[sample_id].item(),
            )
            sample_features.append(channel_features.mean(dim=0))
        return torch.stack(sample_features, dim=0)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, batch):
        return self.predict(self.forward(batch))
