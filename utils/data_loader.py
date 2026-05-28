import os
from collections import OrderedDict

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


SUPPORTED_SPLIT_EXTENSIONS = (".h5", ".parquet")


def _infer_raw_len(x):
    shape = tuple(x.shape)
    if len(shape) == 0:
        raise ValueError("Cannot infer raw length from scalar sample")
    if len(shape) == 1:
        return int(shape[0])
    if len(shape) == 2:
        return int(max(shape))
    return int(shape[-1])


def _metadata_for_sample(raw_len):
    return {
        "raw_len": torch.tensor(int(raw_len), dtype=torch.long),
    }


def _item_metadata(item):
    if isinstance(item, (list, tuple)) and len(item) >= 3 and isinstance(item[2], dict):
        return item[2]
    return {}


def _batch_raw_lengths(batch, fallback_lengths):
    lengths = []
    for item, fallback in zip(batch, fallback_lengths):
        metadata = _item_metadata(item)
        raw_len = metadata.get("raw_len")
        if raw_len is None:
            raw_len = int(fallback)
        elif torch.is_tensor(raw_len):
            raw_len = int(raw_len.item())
        else:
            raw_len = int(raw_len)
        lengths.append(torch.tensor(raw_len, dtype=torch.long))
    return torch.stack(lengths, dim=0)


def _raw_len_for_item(item, fallback):
    metadata = _item_metadata(item)
    raw_len = metadata.get("raw_len")
    if raw_len is None:
        return int(fallback)
    if torch.is_tensor(raw_len):
        return int(raw_len.item())
    return int(raw_len)


class ComposeTransforms:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


class ToChannelFirst:
    def __call__(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)

        x = x.float()
        if x.ndim == 1:
            return x.unsqueeze(0)
        if x.ndim != 2:
            raise ValueError("Expected sample shape [L, C] or [C, L], got %s" % (tuple(x.shape),))
        if x.shape[0] >= x.shape[1]:
            return x.transpose(0, 1).contiguous()
        return x.contiguous()


class ResampleLength:
    def __init__(self, target_len):
        self.target_len = int(target_len)

    def __call__(self, x):
        if self.target_len <= 0 or x.shape[-1] == self.target_len:
            return x
        x = x.unsqueeze(0)
        x = F.interpolate(x, size=self.target_len, mode="linear", align_corners=False)
        return x.squeeze(0).contiguous()


class FFTMagnitude:
    def __call__(self, x):
        length = max(1, int(x.shape[-1]))
        return (torch.fft.rfft(x.float(), dim=-1).abs() / float(length)).contiguous()


class TimeFrequencyPair:
    def __init__(self, time_normalize=None, freq_normalize=None):
        self.time_normalize = time_normalize
        self.freq_normalize = freq_normalize
        self.fft = FFTMagnitude()

    def __call__(self, x):
        time_x = x
        if self.time_normalize is not None:
            time_x = self.time_normalize(time_x)

        freq_x = self.fft(x)
        if self.freq_normalize is not None:
            freq_x = self.freq_normalize(freq_x)

        return {
            "time_x": time_x.contiguous(),
            "freq_x": freq_x.contiguous(),
        }


class TimeFrequencySourcePair:
    def __init__(self, time_normalize=None):
        self.time_normalize = time_normalize

    def __call__(self, x):
        time_x = x
        if self.time_normalize is not None:
            time_x = self.time_normalize(time_x)

        return {
            "time_x": time_x.contiguous(),
            "fft_source_x": x.contiguous(),
        }


def parse_float_list(value):
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [
        float(item.strip())
        for item in str(value).split(",")
        if item.strip()
    ]


class STFTSpectrogram:
    def __init__(self, window_seconds=0.1, stft_window_seconds=0.01,
                 stft_stride_seconds=0.005, band_edges_hz=None,
                 time_normalize=None):
        self.window_seconds = float(window_seconds)
        self.stft_window_seconds = float(stft_window_seconds)
        self.stft_stride_seconds = float(stft_stride_seconds)
        self.band_edges_hz = parse_float_list(
            band_edges_hz or "0,1000,2000,4000,8000,12000"
        )
        self.time_normalize = time_normalize

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.stft_window_seconds <= 0:
            raise ValueError("stft_window_seconds must be > 0")
        if self.stft_stride_seconds <= 0:
            raise ValueError("stft_stride_seconds must be > 0")
        if len(self.band_edges_hz) < 2:
            raise ValueError("stft_band_edges_hz must contain at least two values")
        if any(self.band_edges_hz[i] >= self.band_edges_hz[i + 1]
               for i in range(len(self.band_edges_hz) - 1)):
            raise ValueError("stft_band_edges_hz must be strictly increasing")

        self.target_frames = max(
            1,
            int(
                (self.window_seconds - self.stft_window_seconds)
                / self.stft_stride_seconds
            ) + 1,
        )

    def __call__(self, x):
        if self.time_normalize is not None:
            x = self.time_normalize(x)

        valid_len = int(x.shape[-1])
        if valid_len <= 1:
            raise ValueError("STFT requires at least 2 time samples")

        sample_rate = float(valid_len) / self.window_seconds
        win_length = max(2, int(round(self.stft_window_seconds * sample_rate)))
        hop_length = max(1, int(round(self.stft_stride_seconds * sample_rate)))
        win_length = min(win_length, valid_len)
        n_fft = win_length
        window = torch.hann_window(win_length, device=x.device, dtype=x.dtype)

        spec = torch.stft(
            x.float(),
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        ).abs()
        spec = torch.log1p(spec).contiguous()

        if spec.shape[-1] > self.target_frames:
            spec = spec[..., :self.target_frames]
        elif spec.shape[-1] < self.target_frames:
            spec = F.pad(spec, (0, self.target_frames - spec.shape[-1]))

        freqs = torch.arange(
            spec.shape[-2],
            device=x.device,
            dtype=x.dtype,
        ) * (sample_rate / float(n_fft))

        bands = []
        band_freqs = []
        band_mask = []
        for low_hz, high_hz in zip(self.band_edges_hz[:-1], self.band_edges_hz[1:]):
            selected = (freqs >= float(low_hz)) & (freqs < float(high_hz))
            if selected.any():
                bands.append(spec[:, selected, :].contiguous())
                band_freqs.append(freqs[selected].contiguous())
                band_mask.append(True)
            else:
                bands.append(spec.new_zeros(spec.shape[0], 0, self.target_frames))
                band_freqs.append(freqs.new_zeros(0))
                band_mask.append(False)

        return {
            "stft_bands": bands,
            "stft_freqs": band_freqs,
            "stft_band_mask": torch.tensor(
                band_mask,
                device=x.device,
                dtype=torch.bool,
            ),
            "raw_len": torch.tensor(valid_len, dtype=torch.long),
        }


class TimeSeriesAugment:
    def __init__(self, methods=None, jitter_std=0.01, scale_std=0.1,
                 shift_ratio=0.05, probability=0.5):
        self.methods = set(methods or [])
        self.jitter_std = float(jitter_std)
        self.scale_std = float(scale_std)
        self.shift_ratio = float(shift_ratio)
        self.probability = float(probability)

    def _should_apply(self):
        return torch.rand(1).item() < self.probability

    def _jitter(self, x):
        if self.jitter_std <= 0 or not self._should_apply():
            return x
        return x + torch.randn_like(x) * self.jitter_std

    def _scale(self, x):
        if self.scale_std <= 0 or not self._should_apply():
            return x
        factor = torch.normal(
            mean=1.0,
            std=self.scale_std,
            size=(x.shape[0], 1),
            device=x.device,
            dtype=x.dtype,
        )
        return x * factor

    def _shift(self, x):
        max_shift = int(x.shape[-1] * self.shift_ratio)
        if max_shift <= 0 or not self._should_apply():
            return x
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        if shift == 0:
            return x
        return torch.roll(x, shifts=shift, dims=-1)

    def __call__(self, x):
        if "scale" in self.methods:
            x = self._scale(x)
        if "jitter" in self.methods:
            x = self._jitter(x)
        if "shift" in self.methods:
            x = self._shift(x)
        return x


class PerSampleNormalize:
    def __init__(self, eps=1e-8):
        self.eps = float(eps)

    def __call__(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / std.clamp_min(self.eps)


class PerSampleMinMaxNormalize:
    def __init__(self, eps=1e-8):
        self.eps = float(eps)

    def __call__(self, x):
        min_value = x.amin(dim=-1, keepdim=True)
        max_value = x.amax(dim=-1, keepdim=True)
        return (x - min_value) / (max_value - min_value).clamp_min(self.eps)


class DatasetStatsNormalize:
    def __init__(self, mode, stats, eps=1e-8):
        self.mode = mode
        self.stats = stats
        self.eps = float(eps)

    def __call__(self, x):
        if self.mode == "train_zscore":
            mean = self.stats["mean"].to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            std = self.stats["std"].to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            return (x - mean) / std.clamp_min(self.eps)

        min_value = self.stats["min"].to(device=x.device, dtype=x.dtype).unsqueeze(-1)
        max_value = self.stats["max"].to(device=x.device, dtype=x.dtype).unsqueeze(-1)
        return (x - min_value) / (max_value - min_value).clamp_min(self.eps)


class DummyTarget:
    def __init__(self, value=0):
        self.value = int(value)

    def __call__(self, _):
        return torch.tensor(self.value, dtype=torch.long)


def build_base_transform(target_seq_len=0, input_domain="time"):
    transforms = [ToChannelFirst()]
    if input_domain == "fft_mag":
        transforms.append(FFTMagnitude())
    elif input_domain == "timefreq":
        transforms.append(TimeFrequencyPair())
    elif input_domain == "time":
        transforms.append(ResampleLength(target_seq_len))
    elif input_domain == "time_masked":
        pass
    elif input_domain == "stft":
        pass
    else:
        raise ValueError("Unsupported input_domain: %s" % input_domain)
    return ComposeTransforms(transforms)


def _build_normalizer(data_normalize, dataset_stats=None):
    if data_normalize == "sample_zscore":
        return PerSampleNormalize()
    if data_normalize == "sample_minmax":
        return PerSampleMinMaxNormalize()
    if data_normalize in ["train_zscore", "train_minmax"]:
        if dataset_stats is None:
            raise ValueError("dataset_stats is required for %s" % data_normalize)
        return DatasetStatsNormalize(data_normalize, dataset_stats)
    return None


def build_transform(data_normalize="none", augment_methods=None,
                    jitter_std=0.01, scale_std=0.1, shift_ratio=0.05,
                    augment_probability=0.5, target_seq_len=0,
                    dataset_stats=None, input_domain="time",
                    window_seconds=0.1, stft_window_seconds=0.01,
                    stft_stride_seconds=0.005,
                    stft_band_edges_hz="0,1000,2000,4000,8000,12000",
                    fft_device="cpu"):
    transforms = [ToChannelFirst()]
    methods = list(augment_methods or [])
    if methods:
        transforms.append(TimeSeriesAugment(
            methods=methods,
            jitter_std=jitter_std,
            scale_std=scale_std,
            shift_ratio=shift_ratio,
            probability=augment_probability,
        ))
    if input_domain == "stft":
        transforms.append(STFTSpectrogram(
            window_seconds=window_seconds,
            stft_window_seconds=stft_window_seconds,
            stft_stride_seconds=stft_stride_seconds,
            band_edges_hz=stft_band_edges_hz,
            time_normalize=_build_normalizer(data_normalize, dataset_stats),
        ))
        return ComposeTransforms(transforms)

    if input_domain == "timefreq":
        time_stats = dataset_stats.get("time") if isinstance(dataset_stats, dict) else None
        freq_stats = dataset_stats.get("freq") if isinstance(dataset_stats, dict) else None
        if fft_device == "gpu":
            transforms.append(TimeFrequencySourcePair(
                time_normalize=_build_normalizer(data_normalize, time_stats),
            ))
            return ComposeTransforms(transforms)
        transforms.append(TimeFrequencyPair(
            time_normalize=_build_normalizer(data_normalize, time_stats),
            freq_normalize=_build_normalizer(data_normalize, freq_stats),
        ))
        return ComposeTransforms(transforms)

    if input_domain == "fft_mag":
        if fft_device != "gpu":
            transforms.append(FFTMagnitude())
    elif input_domain == "time":
        transforms.append(ResampleLength(target_seq_len))
    elif input_domain == "time_masked":
        pass
    elif input_domain == "stft":
        pass
    else:
        raise ValueError("Unsupported input_domain: %s" % input_domain)

    if not (input_domain == "fft_mag" and fft_device == "gpu"):
        normalizer = _build_normalizer(data_normalize, dataset_stats)
        if normalizer is not None:
            transforms.append(normalizer)

    return ComposeTransforms(transforms)


def _require_pyarrow():
    if pq is None:
        raise ImportError("pyarrow is required for parquet support.")


def _get_file_format(data_path):
    extension = os.path.splitext(data_path)[1].lower()
    if extension == ".h5":
        return "h5"
    if extension == ".parquet":
        return "parquet"
    raise ValueError("Unsupported data file format: %s" % data_path)


def _normalize_shape(shape):
    if shape is None:
        return None
    return tuple(int(size) for size in shape)


def _first_parquet_value(parquet_file, column_name):
    for batch in parquet_file.iter_batches(batch_size=1, columns=[column_name]):
        if batch.num_rows > 0:
            return batch.column(0)[0].as_py()
    raise ValueError("Parquet file has no rows for column %s" % column_name)


def _labels_to_class_indices(labels):
    labels = np.asarray(labels)
    if labels.size == 0:
        return labels.astype(np.int64)
    if labels.ndim > 1:
        flat_labels = labels.reshape(labels.shape[0], -1)
        if flat_labels.shape[1] > 1:
            return flat_labels.argmax(axis=1).astype(np.int64)
        labels = flat_labels[:, 0]
    return labels.astype(np.int64)


def inspect_h5_file(h5_path, require_targets=True):
    if not os.path.isfile(h5_path):
        raise IOError("H5 file not found: %s" % h5_path)

    with h5py.File(h5_path, "r") as h5_file:
        if "x" not in h5_file:
            raise KeyError("%s must contain root key x" % h5_path)
        has_targets = "y" in h5_file
        if require_targets and not has_targets:
            raise KeyError("%s must contain root key y" % h5_path)

        x_data = h5_file["x"]
        y_data = h5_file["y"] if has_targets else None
        if has_targets and x_data.shape[0] != y_data.shape[0]:
            raise ValueError("x and y must have the same number of samples in %s" % h5_path)

        return {
            "format": "h5",
            "path": h5_path,
            "has_targets": has_targets,
            "samples": int(x_data.shape[0]),
            "x_shape": _normalize_shape(x_data.shape),
            "y_shape": _normalize_shape(y_data.shape) if has_targets else None,
            "x_dtype": str(x_data.dtype),
            "y_dtype": str(y_data.dtype) if has_targets else None,
        }


def inspect_parquet_file(parquet_path, require_targets=True):
    _require_pyarrow()
    if not os.path.isfile(parquet_path):
        raise IOError("Parquet file not found: %s" % parquet_path)

    parquet_file = pq.ParquetFile(parquet_path)
    column_names = list(parquet_file.schema_arrow.names)
    if "samples" not in column_names:
        raise KeyError("%s must contain parquet column samples" % parquet_path)

    has_targets = "labels" in column_names
    if require_targets and not has_targets:
        raise KeyError("%s must contain parquet column labels" % parquet_path)

    sample_count = int(parquet_file.metadata.num_rows)
    if sample_count <= 0:
        raise ValueError("Parquet file has no rows: %s" % parquet_path)

    sample = np.asarray(_first_parquet_value(parquet_file, "samples"))
    x_shape = (sample_count,) + tuple(int(size) for size in sample.shape)

    y_shape = None
    y_dtype = None
    if has_targets:
        label = np.asarray(_first_parquet_value(parquet_file, "labels"))
        if label.ndim == 0:
            y_shape = (sample_count,)
        else:
            y_shape = (sample_count,) + tuple(int(size) for size in label.shape)
        y_dtype = str(label.dtype)

    return {
        "format": "parquet",
        "path": parquet_path,
        "has_targets": has_targets,
        "samples": sample_count,
        "x_shape": x_shape,
        "y_shape": y_shape,
        "x_dtype": str(sample.dtype),
        "y_dtype": y_dtype,
    }


def inspect_data_file(data_path, require_targets=True):
    if _get_file_format(data_path) == "h5":
        return inspect_h5_file(data_path, require_targets=require_targets)
    return inspect_parquet_file(data_path, require_targets=require_targets)


def _load_labels(data_path):
    if _get_file_format(data_path) == "h5":
        with h5py.File(data_path, "r") as h5_file:
            if "y" not in h5_file:
                raise KeyError("%s must contain root key y" % data_path)
            return np.asarray(h5_file["y"][:])

    _require_pyarrow()
    parquet_file = pq.ParquetFile(data_path)
    labels = []
    for batch in parquet_file.iter_batches(batch_size=4096, columns=["labels"]):
        labels.extend(batch.column(0).to_pylist())
    return np.asarray(labels)


def infer_num_classes_from_file(data_path):
    metadata = inspect_data_file(data_path, require_targets=False)
    if not metadata["has_targets"]:
        return 0

    labels = _labels_to_class_indices(_load_labels(data_path))
    if labels.size == 0:
        return 0
    return int(labels.max()) + 1


def _compute_stats_for_transform(data_paths, data_normalize, transform):
    sum_x = None
    sum_x2 = None
    min_x = None
    max_x = None
    count = 0

    for data_path in data_paths:
        dataset = build_dataset(
            data_path,
            transform=transform,
            target_transform=None,
            as_tensor=True,
            return_index=False,
            require_targets=False,
        )
        try:
            for index in range(len(dataset)):
                x, _ = dataset[index]
                x = x.float()
                if data_normalize == "train_zscore":
                    x_sum = x.sum(dim=-1)
                    x_sum2 = (x * x).sum(dim=-1)
                    if sum_x is None:
                        sum_x = x_sum
                        sum_x2 = x_sum2
                    else:
                        sum_x += x_sum
                        sum_x2 += x_sum2
                    count += int(x.shape[-1])
                else:
                    current_min = x.amin(dim=-1)
                    current_max = x.amax(dim=-1)
                    if min_x is None:
                        min_x = current_min
                        max_x = current_max
                    else:
                        min_x = torch.minimum(min_x, current_min)
                        max_x = torch.maximum(max_x, current_max)
        finally:
            dataset.close()

    if data_normalize == "train_zscore":
        if count <= 0:
            raise ValueError("Could not compute train-set z-score statistics")
        mean = sum_x / float(count)
        variance = sum_x2 / float(count) - mean * mean
        variance = torch.clamp(variance, min=0.0)
        return {"mean": mean, "std": torch.sqrt(variance)}

    if min_x is None or max_x is None:
        raise ValueError("Could not compute train-set min-max statistics")
    return {"min": min_x, "max": max_x}


def compute_dataset_stats(data_paths, data_normalize="none", target_seq_len=0,
                          input_domain="time"):
    if data_normalize not in ["train_zscore", "train_minmax"]:
        return None
    if len(data_paths) == 0:
        raise ValueError("data_paths is empty")

    if input_domain == "timefreq":
        return {
            "time": _compute_stats_for_transform(
                data_paths,
                data_normalize,
                ToChannelFirst(),
            ),
            "freq": _compute_stats_for_transform(
                data_paths,
                data_normalize,
                ComposeTransforms([ToChannelFirst(), FFTMagnitude()]),
            ),
        }

    base_transform = build_base_transform(
        target_seq_len=target_seq_len,
        input_domain=input_domain,
    )
    return _compute_stats_for_transform(data_paths, data_normalize, base_transform)


class H5Dataset(Dataset):
    def __init__(self, h5_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, return_metadata=False,
                 require_targets=True):
        metadata = inspect_h5_file(h5_path, require_targets=require_targets)
        self.data_path = h5_path
        self.file_format = "h5"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.return_metadata = bool(return_metadata)
        self.require_targets = require_targets
        self.length = metadata["samples"]
        self.source_has_targets = metadata["has_targets"]
        self.has_targets = bool(require_targets and self.source_has_targets)
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"] if self.has_targets else None

        self.h5_file = None
        self.x_data = None
        self.y_data = None

    def _open_file(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.data_path, "r")
            self.x_data = self.h5_file["x"]
            self.y_data = self.h5_file["y"] if self.has_targets else None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self._open_file()
        x = np.asarray(self.x_data[index])
        y = np.asarray(self.y_data[index]) if self.has_targets else np.int64(0)
        raw_len = _infer_raw_len(x)

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            y = torch.from_numpy(np.asarray(y).copy()) if np.asarray(y).shape else torch.tensor(y)

        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)

        if self.return_metadata:
            return x, y, _metadata_for_sample(raw_len)
        if self.return_index:
            return x, y, index
        return x, y

    def close(self):
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None
            self.x_data = None
            self.y_data = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["h5_file"] = None
        state["x_data"] = None
        state["y_data"] = None
        return state


class ParquetDataset(Dataset):
    def __init__(self, parquet_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, return_metadata=False,
                 require_targets=True, parquet_cache_row_groups=2):
        metadata = inspect_parquet_file(parquet_path, require_targets=require_targets)
        self.data_path = parquet_path
        self.file_format = "parquet"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.return_metadata = bool(return_metadata)
        self.require_targets = require_targets
        self.length = metadata["samples"]
        self.source_has_targets = metadata["has_targets"]
        self.has_targets = bool(require_targets and self.source_has_targets)
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"] if self.has_targets else None
        self.parquet_cache_row_groups = max(1, int(parquet_cache_row_groups))
        self.row_group_lengths = self._get_row_group_lengths()
        self.row_group_cum_lengths = np.cumsum(self.row_group_lengths, dtype=np.int64)
        self.parquet_file = None
        self.row_group_cache = OrderedDict()

    def _get_row_group_lengths(self):
        _require_pyarrow()
        parquet_file = pq.ParquetFile(self.data_path)
        lengths = []
        for row_group_index in range(parquet_file.metadata.num_row_groups):
            row_group = parquet_file.metadata.row_group(row_group_index)
            lengths.append(int(row_group.num_rows))
        return lengths

    def _open_file(self):
        if self.parquet_file is None:
            self.parquet_file = pq.ParquetFile(self.data_path)

    def _locate_row_group(self, index):
        row_group_index = int(np.searchsorted(self.row_group_cum_lengths, index, side="right"))
        row_group_start = 0 if row_group_index == 0 else int(self.row_group_cum_lengths[row_group_index - 1])
        local_index = int(index - row_group_start)
        return row_group_index, local_index

    def _load_row_group(self, row_group_index):
        self._open_file()
        if row_group_index in self.row_group_cache:
            table = self.row_group_cache.pop(row_group_index)
            self.row_group_cache[row_group_index] = table
            return table

        columns = ["samples"]
        if self.has_targets:
            columns.append("labels")
        table = self.parquet_file.read_row_group(row_group_index, columns=columns)
        self.row_group_cache[row_group_index] = table
        while len(self.row_group_cache) > self.parquet_cache_row_groups:
            self.row_group_cache.popitem(last=False)
        return table

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        row_group_index, local_index = self._locate_row_group(index)
        table = self._load_row_group(row_group_index)
        x = np.asarray(table["samples"][local_index].as_py())
        y = np.asarray(table["labels"][local_index].as_py()) if self.has_targets else np.int64(0)
        raw_len = _infer_raw_len(x)

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            y = torch.from_numpy(np.asarray(y).copy()) if np.asarray(y).shape else torch.tensor(y)

        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)

        if self.return_metadata:
            return x, y, _metadata_for_sample(raw_len)
        if self.return_index:
            return x, y, index
        return x, y

    def close(self):
        self.parquet_file = None
        self.row_group_cache = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["parquet_file"] = None
        state["row_group_cache"] = OrderedDict()
        return state


def build_dataset(data_path, **dataset_kwargs):
    parquet_cache_row_groups = dataset_kwargs.pop("parquet_cache_row_groups", 2)
    if _get_file_format(data_path) == "h5":
        return H5Dataset(data_path, **dataset_kwargs)
    return ParquetDataset(
        data_path,
        parquet_cache_row_groups=parquet_cache_row_groups,
        **dataset_kwargs,
    )


class MultiFileDataset(Dataset):
    def __init__(self, data_paths, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, check_same_shape=True,
                 return_metadata=False, require_targets=True,
                 parquet_cache_row_groups=2):
        if len(data_paths) == 0:
            raise ValueError("data_paths is empty")

        self.file_paths = list(data_paths)
        self.return_index = return_index
        self.return_metadata = bool(return_metadata)
        self.datasets = []
        self.cum_lengths = []
        self.length = 0

        for data_path in self.file_paths:
            dataset = build_dataset(
                data_path,
                transform=transform,
                target_transform=target_transform,
                as_tensor=as_tensor,
                return_index=False,
                return_metadata=return_metadata,
                require_targets=require_targets,
                parquet_cache_row_groups=parquet_cache_row_groups,
            )
            self.datasets.append(dataset)
            self.length += len(dataset)
            self.cum_lengths.append(self.length)

        first_dataset = self.datasets[0]
        self.x_shape = first_dataset.x_shape
        self.y_shape = first_dataset.y_shape
        self.x_dtype = first_dataset.x_dtype
        self.y_dtype = first_dataset.y_dtype

        if check_same_shape:
            self._check_same_shape()

    def _check_same_shape(self):
        for dataset in self.datasets:
            if dataset.x_shape != self.x_shape:
                raise ValueError("x_shape mismatch: %s vs %s" % (dataset.x_shape, self.x_shape))
            if dataset.y_shape != self.y_shape:
                raise ValueError("y_shape mismatch: %s vs %s" % (dataset.y_shape, self.y_shape))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index < 0:
            index = self.length + index
        if index < 0 or index >= self.length:
            raise IndexError("index out of range")

        dataset_id = 0
        start = 0
        while index >= self.cum_lengths[dataset_id]:
            start = self.cum_lengths[dataset_id]
            dataset_id += 1

        local_index = index - start
        item = self.datasets[dataset_id][local_index]
        if self.return_metadata:
            x, y, metadata = item
            if self.return_index:
                metadata = dict(metadata)
                metadata["index"] = torch.tensor(int(index), dtype=torch.long)
            return x, y, metadata

        x, y = item
        if self.return_index:
            return x, y, index
        return x, y

    def close(self):
        for dataset in self.datasets:
            dataset.close()


def dataset_entries(dataset):
    if isinstance(dataset, MultiFileDataset):
        entries = []
        for child_dataset in dataset.datasets:
            entries.extend(dataset_entries(child_dataset))
        return entries

    data_path = getattr(dataset, "data_path", None)
    if data_path is None:
        raise TypeError("Unsupported dataset type: %s" % type(dataset).__name__)

    return [{
        "path": data_path,
        "samples": len(dataset),
    }]


def pad_time_collate(batch, flatten_channels=False):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    max_len = max(int(x.shape[-1]) for x in xs)
    padded_xs = []
    time_masks = []
    output_ys = []
    raw_lengths = []

    for item, x, y in zip(batch, xs, ys):
        valid_len = int(x.shape[-1])
        raw_len = _raw_len_for_item(item, valid_len)
        if flatten_channels:
            for channel_id in range(int(x.shape[0])):
                channel_x = x[channel_id:channel_id + 1]
                if valid_len < max_len:
                    channel_x = F.pad(channel_x, (0, max_len - valid_len))
                padded_xs.append(channel_x)

                mask = torch.zeros(max_len, dtype=torch.bool)
                mask[:valid_len] = True
                time_masks.append(mask)
                output_ys.append(y)
                raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))
            continue

        if valid_len < max_len:
            x = F.pad(x, (0, max_len - valid_len))
        padded_xs.append(x)

        mask = torch.zeros(max_len, dtype=torch.bool)
        mask[:valid_len] = True
        time_masks.append(mask)
        output_ys.append(y)
        raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))

    y0 = output_ys[0]
    if torch.is_tensor(y0):
        y = torch.stack(output_ys, dim=0)
    else:
        y = torch.as_tensor(output_ys)

    return {
        "time_x": torch.stack(padded_xs, dim=0),
        "time_mask": torch.stack(time_masks, dim=0),
        "raw_len": torch.stack(raw_lengths, dim=0),
        "y": y,
    }


def pad_frequency_collate(batch, max_freq_bins=600, flatten_channels=False):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    max_freq_bins = int(max_freq_bins)
    if max_freq_bins > 0:
        freq_output_len = max_freq_bins
    else:
        freq_output_len = max(max(0, int(x.shape[-1]) - 1) for x in xs)
    padded_xs = []
    freq_masks = []

    output_ys = []
    raw_lengths = []

    for item, x, y in zip(batch, xs, ys):
        raw_len = _raw_len_for_item(item, int(x.shape[-1]))
        valid_len = int(x.shape[-1])
        if valid_len > 0:
            x = x[..., 1:]
            valid_len -= 1
        valid_len = min(valid_len, freq_output_len)
        x = x[..., :valid_len]
        if flatten_channels:
            for channel_id in range(int(x.shape[0])):
                channel_x = x[channel_id:channel_id + 1]
                if valid_len < freq_output_len:
                    channel_x = F.pad(channel_x, (0, freq_output_len - valid_len))
                padded_xs.append(channel_x)

                mask = torch.zeros(freq_output_len, dtype=torch.bool)
                mask[:valid_len] = True
                freq_masks.append(mask)
                output_ys.append(y)
                raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))
            continue

        if valid_len < freq_output_len:
            x = F.pad(x, (0, freq_output_len - valid_len))
        padded_xs.append(x)

        mask = torch.zeros(freq_output_len, dtype=torch.bool)
        mask[:valid_len] = True
        freq_masks.append(mask)
        output_ys.append(y)
        raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))

    y0 = output_ys[0]
    if torch.is_tensor(y0):
        y = torch.stack(output_ys, dim=0)
    else:
        y = torch.as_tensor(output_ys)

    return {
        "freq_x": torch.stack(padded_xs, dim=0),
        "freq_mask": torch.stack(freq_masks, dim=0),
        "raw_len": torch.stack(raw_lengths, dim=0),
        "y": y,
    }


def pad_timefreq_collate(batch, max_freq_bins=600, flatten_channels=False):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]

    max_time_len = max(int(x["time_x"].shape[-1]) for x in xs)
    max_freq_bins = int(max_freq_bins)
    if max_freq_bins > 0:
        freq_output_len = max_freq_bins
    else:
        freq_output_len = max(max(0, int(x["freq_x"].shape[-1]) - 1) for x in xs)
    padded_time_xs = []
    padded_freq_xs = []
    time_masks = []
    freq_masks = []
    output_ys = []
    raw_lengths = []

    for item, x, y in zip(batch, xs, ys):
        time_x = x["time_x"]
        freq_x = x["freq_x"]

        valid_time_len = int(time_x.shape[-1])
        raw_len = _raw_len_for_item(item, valid_time_len)

        valid_freq_len = int(freq_x.shape[-1])
        if valid_freq_len > 0:
            freq_x = freq_x[..., 1:]
            valid_freq_len -= 1
        valid_freq_len = min(valid_freq_len, freq_output_len)
        freq_x = freq_x[..., :valid_freq_len]

        if flatten_channels:
            num_channels = int(time_x.shape[0])
            if int(freq_x.shape[0]) != num_channels:
                raise ValueError(
                    "time_x/freq_x channel mismatch: %d vs %d"
                    % (num_channels, int(freq_x.shape[0]))
                )
            for channel_id in range(num_channels):
                channel_time_x = time_x[channel_id:channel_id + 1]
                if valid_time_len < max_time_len:
                    channel_time_x = F.pad(
                        channel_time_x,
                        (0, max_time_len - valid_time_len),
                    )
                padded_time_xs.append(channel_time_x)

                time_mask = torch.zeros(max_time_len, dtype=torch.bool)
                time_mask[:valid_time_len] = True
                time_masks.append(time_mask)

                channel_freq_x = freq_x[channel_id:channel_id + 1]
                if valid_freq_len < freq_output_len:
                    channel_freq_x = F.pad(
                        channel_freq_x,
                        (0, freq_output_len - valid_freq_len),
                    )
                padded_freq_xs.append(channel_freq_x)

                freq_mask = torch.zeros(freq_output_len, dtype=torch.bool)
                freq_mask[:valid_freq_len] = True
                freq_masks.append(freq_mask)
                output_ys.append(y)
                raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))
            continue

        if valid_time_len < max_time_len:
            time_x = F.pad(time_x, (0, max_time_len - valid_time_len))
        padded_time_xs.append(time_x)

        time_mask = torch.zeros(max_time_len, dtype=torch.bool)
        time_mask[:valid_time_len] = True
        time_masks.append(time_mask)

        if valid_freq_len < freq_output_len:
            freq_x = F.pad(freq_x, (0, freq_output_len - valid_freq_len))
        padded_freq_xs.append(freq_x)

        freq_mask = torch.zeros(freq_output_len, dtype=torch.bool)
        freq_mask[:valid_freq_len] = True
        freq_masks.append(freq_mask)
        output_ys.append(y)
        raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))

    y0 = output_ys[0]
    if torch.is_tensor(y0):
        y = torch.stack(output_ys, dim=0)
    else:
        y = torch.as_tensor(output_ys)

    return {
        "time_x": torch.stack(padded_time_xs, dim=0),
        "time_mask": torch.stack(time_masks, dim=0),
        "freq_x": torch.stack(padded_freq_xs, dim=0),
        "freq_mask": torch.stack(freq_masks, dim=0),
        "raw_len": torch.stack(raw_lengths, dim=0),
        "y": y,
    }


def pad_gpu_frequency_collate(batch, max_freq_bins=600, data_normalize="none",
                              dataset_stats=None, flatten_channels=False):
    collated = pad_time_collate(batch, flatten_channels=flatten_channels)
    collated["fft_max_freq_bins"] = int(max_freq_bins)
    collated["fft_normalize"] = data_normalize
    collated["fft_stats"] = dataset_stats
    return collated


def pad_gpu_timefreq_collate(batch, max_freq_bins=600, data_normalize="none",
                             dataset_stats=None, flatten_channels=False):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]

    max_time_len = max(int(x["time_x"].shape[-1]) for x in xs)
    max_source_len = max(int(x["fft_source_x"].shape[-1]) for x in xs)
    padded_time_xs = []
    padded_source_xs = []
    time_masks = []
    source_masks = []
    output_ys = []
    raw_lengths = []

    for item, x, y in zip(batch, xs, ys):
        time_x = x["time_x"]
        source_x = x["fft_source_x"]

        valid_time_len = int(time_x.shape[-1])
        raw_len = _raw_len_for_item(item, valid_time_len)

        valid_source_len = int(source_x.shape[-1])
        if flatten_channels:
            num_channels = int(time_x.shape[0])
            if int(source_x.shape[0]) != num_channels:
                raise ValueError(
                    "time_x/fft_source_x channel mismatch: %d vs %d"
                    % (num_channels, int(source_x.shape[0]))
                )
            for channel_id in range(num_channels):
                channel_time_x = time_x[channel_id:channel_id + 1]
                if valid_time_len < max_time_len:
                    channel_time_x = F.pad(
                        channel_time_x,
                        (0, max_time_len - valid_time_len),
                    )
                padded_time_xs.append(channel_time_x)

                time_mask = torch.zeros(max_time_len, dtype=torch.bool)
                time_mask[:valid_time_len] = True
                time_masks.append(time_mask)

                channel_source_x = source_x[channel_id:channel_id + 1]
                if valid_source_len < max_source_len:
                    channel_source_x = F.pad(
                        channel_source_x,
                        (0, max_source_len - valid_source_len),
                    )
                padded_source_xs.append(channel_source_x)

                source_mask = torch.zeros(max_source_len, dtype=torch.bool)
                source_mask[:valid_source_len] = True
                source_masks.append(source_mask)
                output_ys.append(y)
                raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))
            continue

        if valid_time_len < max_time_len:
            time_x = F.pad(time_x, (0, max_time_len - valid_time_len))
        padded_time_xs.append(time_x)

        time_mask = torch.zeros(max_time_len, dtype=torch.bool)
        time_mask[:valid_time_len] = True
        time_masks.append(time_mask)

        if valid_source_len < max_source_len:
            source_x = F.pad(source_x, (0, max_source_len - valid_source_len))
        padded_source_xs.append(source_x)

        source_mask = torch.zeros(max_source_len, dtype=torch.bool)
        source_mask[:valid_source_len] = True
        source_masks.append(source_mask)
        output_ys.append(y)
        raw_lengths.append(torch.tensor(raw_len, dtype=torch.long))

    y0 = output_ys[0]
    if torch.is_tensor(y0):
        y = torch.stack(output_ys, dim=0)
    else:
        y = torch.as_tensor(output_ys)

    freq_stats = dataset_stats.get("freq") if isinstance(dataset_stats, dict) else None
    return {
        "time_x": torch.stack(padded_time_xs, dim=0),
        "time_mask": torch.stack(time_masks, dim=0),
        "fft_source_x": torch.stack(padded_source_xs, dim=0),
        "fft_source_mask": torch.stack(source_masks, dim=0),
        "fft_max_freq_bins": int(max_freq_bins),
        "fft_normalize": data_normalize,
        "fft_stats": freq_stats,
        "raw_len": torch.stack(raw_lengths, dim=0),
        "y": y,
    }


def _normalize_frequency_spectrum(spec, data_normalize, stats=None, eps=1e-8):
    if data_normalize == "sample_zscore":
        mean = spec.mean(dim=-1, keepdim=True)
        std = spec.std(dim=-1, keepdim=True, unbiased=False)
        return (spec - mean) / std.clamp_min(eps)
    if data_normalize == "sample_minmax":
        min_value = spec.amin(dim=-1, keepdim=True)
        max_value = spec.amax(dim=-1, keepdim=True)
        return (spec - min_value) / (max_value - min_value).clamp_min(eps)
    if data_normalize == "train_zscore":
        if stats is None:
            raise ValueError("fft_stats is required for train_zscore GPU FFT")
        mean = stats["mean"].to(device=spec.device, dtype=spec.dtype).view(1, -1, 1)
        std = stats["std"].to(device=spec.device, dtype=spec.dtype).view(1, -1, 1)
        return (spec - mean) / std.clamp_min(eps)
    if data_normalize == "train_minmax":
        if stats is None:
            raise ValueError("fft_stats is required for train_minmax GPU FFT")
        min_value = stats["min"].to(device=spec.device, dtype=spec.dtype).view(1, -1, 1)
        max_value = stats["max"].to(device=spec.device, dtype=spec.dtype).view(1, -1, 1)
        return (spec - min_value) / (max_value - min_value).clamp_min(eps)
    return spec


def _gpu_fft_to_frequency(time_x, time_mask, max_freq_bins, data_normalize, stats):
    if time_x.ndim != 3:
        raise ValueError("GPU FFT expects input shape [B, C, L], got %s" % (tuple(time_x.shape),))

    batch_size, num_channels, seq_len = time_x.shape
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

    max_freq_bins = int(max_freq_bins)
    if max_freq_bins > 0:
        freq_output_len = max_freq_bins
    else:
        freq_output_len = int((valid_lengths // 2).max().item())

    freq_x = time_x.new_zeros(batch_size, num_channels, freq_output_len)
    freq_mask = torch.zeros(
        batch_size,
        freq_output_len,
        device=time_x.device,
        dtype=torch.bool,
    )

    if freq_output_len <= 0:
        return freq_x.contiguous(), freq_mask

    for valid_len_tensor in torch.unique(valid_lengths):
        valid_len = int(valid_len_tensor.item())
        indices = torch.nonzero(valid_lengths == valid_len_tensor, as_tuple=False).flatten()
        source = time_x.index_select(0, indices)[..., :valid_len]
        spec = torch.fft.rfft(source.float(), dim=-1).abs() / float(valid_len)
        spec = _normalize_frequency_spectrum(
            spec,
            data_normalize,
            stats=stats,
        )
        if spec.size(-1) > 0:
            spec = spec[..., 1:]
        copy_len = min(int(spec.size(-1)), freq_output_len)
        if copy_len > 0:
            freq_x[indices, :, :copy_len] = spec[..., :copy_len].to(dtype=freq_x.dtype)
            freq_mask[indices, :copy_len] = True

    return freq_x.contiguous(), freq_mask


def apply_gpu_fft_batch(batch, args):
    if getattr(args, "fft_device", "cpu") != "gpu":
        return batch
    if not isinstance(batch, dict):
        return batch
    if "freq_x" in batch:
        return batch

    data_normalize = batch.pop("fft_normalize", getattr(args, "data_normalize", "none"))
    max_freq_bins = batch.pop("fft_max_freq_bins", getattr(args, "freq_max_bins", 0))
    stats = batch.pop("fft_stats", None)

    if getattr(args, "input_domain", "") == "fft_mag":
        time_x = batch["time_x"]
        time_mask = batch.get("time_mask")
        freq_x, freq_mask = _gpu_fft_to_frequency(
            time_x,
            time_mask,
            max_freq_bins,
            data_normalize,
            stats,
        )
        output = {
            "freq_x": freq_x,
            "freq_mask": freq_mask,
        }
        if "y" in batch:
            output["y"] = batch["y"]
        if "raw_len" in batch:
            output["raw_len"] = batch["raw_len"]
        return output

    if getattr(args, "input_domain", "") == "timefreq" and "fft_source_x" in batch:
        source_x = batch.pop("fft_source_x")
        source_mask = batch.pop("fft_source_mask", batch.get("time_mask"))
        freq_x, freq_mask = _gpu_fft_to_frequency(
            source_x,
            source_mask,
            max_freq_bins,
            data_normalize,
            stats,
        )
        batch["freq_x"] = freq_x
        batch["freq_mask"] = freq_mask
        return batch

    return batch


def pad_stft_collate(batch):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]

    num_bands = len(xs[0]["stft_bands"])
    num_channels = int(xs[0]["stft_bands"][0].shape[0])
    num_frames = max(
        int(band.shape[-1])
        for x in xs
        for band in x["stft_bands"]
    )
    max_band_bins = []
    for band_id in range(num_bands):
        max_len = max(int(x["stft_bands"][band_id].shape[-2]) for x in xs)
        max_band_bins.append(max(1, max_len))
    max_freq_bins = max(max_band_bins)

    stft_xs = []
    stft_bin_masks = []
    stft_freqs = []
    stft_band_masks = []
    for x in xs:
        sample_bands = []
        sample_bin_masks = []
        sample_freqs = []
        for band_id in range(num_bands):
            band = x["stft_bands"][band_id]
            freqs = x["stft_freqs"][band_id]
            valid_bins = int(band.shape[-2])

            padded_band = band.new_zeros(num_channels, max_freq_bins, num_frames)
            if valid_bins > 0:
                padded_band[:, :valid_bins, :band.shape[-1]] = band
            sample_bands.append(padded_band)

            bin_mask = torch.zeros(max_freq_bins, dtype=torch.bool)
            bin_mask[:valid_bins] = True
            sample_bin_masks.append(bin_mask)

            padded_freqs = freqs.new_zeros(max_freq_bins)
            if valid_bins > 0:
                padded_freqs[:valid_bins] = freqs
            sample_freqs.append(padded_freqs)

        stft_xs.append(torch.stack(sample_bands, dim=0))
        stft_bin_masks.append(torch.stack(sample_bin_masks, dim=0))
        stft_freqs.append(torch.stack(sample_freqs, dim=0))
        stft_band_masks.append(x["stft_band_mask"].to(dtype=torch.bool))

    y0 = ys[0]
    if torch.is_tensor(y0):
        y = torch.stack(ys, dim=0)
    else:
        y = torch.as_tensor(ys)

    return {
        "stft_x": torch.stack(stft_xs, dim=0),
        "stft_bin_mask": torch.stack(stft_bin_masks, dim=0),
        "stft_band_mask": torch.stack(stft_band_masks, dim=0),
        "stft_freqs": torch.stack(stft_freqs, dim=0),
        "raw_len": _batch_raw_lengths(
            batch,
            [
                int(x["raw_len"].item()) if torch.is_tensor(x.get("raw_len"))
                else int(x.get("raw_len", 0))
                for x in xs
            ],
        ),
        "y": y,
    }


def build_file_dataloader(data_path, batch_size=64, shuffle=False, num_workers=0,
                          drop_last=False, pin_memory=False, persistent_workers=False,
                          **dataset_kwargs):
    check_same_shape = dataset_kwargs.pop("check_same_shape", True)
    collate_fn = dataset_kwargs.pop("collate_fn", None)
    distributed = bool(dataset_kwargs.pop("distributed", False))

    if isinstance(data_path, (list, tuple)):
        dataset = MultiFileDataset(
            data_path,
            check_same_shape=check_same_shape,
            **dataset_kwargs
        )
    else:
        dataset = build_dataset(data_path, **dataset_kwargs)

    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            shuffle=shuffle,
            drop_last=drop_last,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers and num_workers > 0),
        collate_fn=collate_fn,
    )
