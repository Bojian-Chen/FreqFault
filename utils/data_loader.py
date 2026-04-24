import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


DEFAULT_SPLIT_FILES = {
    "train": "train.h5",
    "val": "val.h5",
    "test": "test.h5",
}

SUPPORTED_SPLIT_EXTENSIONS = (".h5", ".parquet")


class ComposeTransforms:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


class ToChannelFirst:
    """Convert one sample from [length, channel] to [channel, length]."""

    def __call__(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)

        x = x.float()

        if x.ndim == 1:
            return x.unsqueeze(0)

        if x.ndim != 2:
            raise ValueError(
                "Expected one sample with shape [L, C] or [C, L], got %s"
                % (tuple(x.shape),)
            )

        if x.shape[0] >= x.shape[1]:
            return x.transpose(0, 1).contiguous()

        return x.contiguous()


class PerSampleNormalize:
    """Normalize each sample with its own per-channel mean and std."""

    def __init__(self, eps=1e-6):
        self.eps = eps

    def __call__(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / std.clamp_min(self.eps)


class ResampleLength:
    """Resample a [channel, length] sample to a fixed sequence length."""

    def __init__(self, target_len):
        self.target_len = target_len

    def __call__(self, x):
        if self.target_len <= 0:
            return x

        current_len = x.shape[-1]
        if current_len == self.target_len:
            return x

        x = x.unsqueeze(0)
        x = F.interpolate(
            x,
            size=self.target_len,
            mode="linear",
            align_corners=False,
        )
        return x.squeeze(0).contiguous()


class TimeSeriesAugment:
    """Simple time-series augmentation used only for training data."""

    def __init__(self, methods=None, jitter_std=0.01, scale_std=0.1,
                 shift_ratio=0.05, probability=0.5):
        self.methods = set(methods or [])
        self.jitter_std = jitter_std
        self.scale_std = scale_std
        self.shift_ratio = shift_ratio
        self.probability = probability

    def _should_apply(self):
        return torch.rand(1).item() < self.probability

    def _jitter(self, x):
        if self.jitter_std <= 0 or not self._should_apply():
            return x
        return x + torch.randn_like(x) * self.jitter_std

    def _scale(self, x):
        if self.scale_std <= 0 or not self._should_apply():
            return x
        scale = torch.normal(
            mean=1.0,
            std=self.scale_std,
            size=(x.shape[0], 1),
            device=x.device,
            dtype=x.dtype,
        )
        return x * scale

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


class DummyTarget:
    """Replace labels with a fixed scalar target for unlabeled pretraining."""

    def __init__(self, value=0):
        self.value = int(value)

    def __call__(self, _):
        return torch.tensor(self.value, dtype=torch.long)


def build_transform(normalize_per_sample=True, augment=False,
                    jitter_std=0.01, scale_std=0.1, shift_ratio=0.05,
                    augment_probability=0.5, target_seq_len=0,
                    augment_methods=None):
    transforms = [ToChannelFirst()]
    transforms.append(ResampleLength(target_len=target_seq_len))
    augment_methods = list(augment_methods or [])
    if augment and len(augment_methods) > 0:
        transforms.append(TimeSeriesAugment(
            methods=augment_methods,
            jitter_std=jitter_std,
            scale_std=scale_std,
            shift_ratio=shift_ratio,
            probability=augment_probability,
        ))
    if normalize_per_sample:
        transforms.append(PerSampleNormalize())
    return ComposeTransforms(transforms)


def _get_file_format(data_path):
    extension = os.path.splitext(data_path)[1].lower()
    if extension == ".h5":
        return "h5"
    if extension == ".parquet":
        return "parquet"
    raise ValueError("Unsupported data file format: %s" % data_path)


def _require_pyarrow():
    if pq is None:
        raise ImportError(
            "pyarrow is required for parquet support, but it is not installed."
        )


def _normalize_shape(shape):
    if shape is None:
        return None
    return tuple(int(size) for size in shape)


def _first_parquet_value(parquet_file, column_name):
    for batch in parquet_file.iter_batches(batch_size=1, columns=[column_name]):
        if batch.num_rows == 0:
            continue
        return batch.column(0)[0].as_py()
    raise ValueError("Parquet file has no rows for column %s" % column_name)


def inspect_h5_file(h5_path, require_targets=True):
    if not os.path.isfile(h5_path):
        raise IOError("HDF5 file not found: %s" % h5_path)

    with h5py.File(h5_path, "r") as h5_file:
        keys = sorted(list(h5_file.keys()))
        if "x" not in h5_file:
            raise KeyError("%s must contain root key x, got %s" % (h5_path, keys))

        has_targets = "y" in h5_file
        if require_targets and not has_targets:
            raise KeyError("%s must contain root key y, got %s" % (h5_path, keys))

        x_data = h5_file["x"]
        y_data = h5_file["y"] if has_targets else None

        if has_targets and x_data.shape[0] != y_data.shape[0]:
            raise ValueError(
                "x and y must have the same length: %s vs %s"
                % (x_data.shape[0], y_data.shape[0])
            )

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
        raise KeyError(
            "%s must contain parquet column samples, got %s"
            % (parquet_path, column_names)
        )

    has_targets = "labels" in column_names
    if require_targets and not has_targets:
        raise KeyError(
            "%s must contain parquet column labels, got %s"
            % (parquet_path, column_names)
        )

    sample_count = int(parquet_file.metadata.num_rows)
    if sample_count <= 0:
        raise ValueError("Parquet file has no rows: %s" % parquet_path)

    sample_array = np.asarray(_first_parquet_value(parquet_file, "samples"))
    x_shape = (sample_count,) + tuple(int(size) for size in sample_array.shape)

    if has_targets:
        label_array = np.asarray(_first_parquet_value(parquet_file, "labels"))
        if label_array.ndim == 0:
            y_shape = (sample_count,)
        else:
            y_shape = (sample_count,) + tuple(int(size) for size in label_array.shape)
        y_dtype = str(label_array.dtype)
    else:
        y_shape = None
        y_dtype = None

    return {
        "format": "parquet",
        "path": parquet_path,
        "has_targets": has_targets,
        "samples": sample_count,
        "x_shape": x_shape,
        "y_shape": y_shape,
        "x_dtype": str(sample_array.dtype),
        "y_dtype": y_dtype,
    }


def inspect_data_file(data_path, require_targets=True):
    file_format = _get_file_format(data_path)
    if file_format == "h5":
        return inspect_h5_file(data_path, require_targets=require_targets)
    return inspect_parquet_file(data_path, require_targets=require_targets)


def infer_num_classes_from_file(data_path):
    metadata = inspect_data_file(data_path, require_targets=False)
    if not metadata["has_targets"]:
        return 0

    file_format = metadata["format"]
    if file_format == "h5":
        with h5py.File(data_path, "r") as h5_file:
            labels = np.asarray(h5_file["y"][:])
    else:
        _require_pyarrow()
        labels = np.asarray(pq.read_table(data_path, columns=["labels"])["labels"].to_pylist())

    if labels.size == 0:
        return 0

    if labels.ndim > 1:
        flat_labels = labels.reshape(labels.shape[0], -1)
        if flat_labels.shape[1] > 1:
            return int(flat_labels.shape[1])
        labels = flat_labels[:, 0]

    return int(labels.max()) + 1


class H5Dataset(Dataset):
    """Read an H5 file with root datasets x and optional y."""

    def __init__(self, h5_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, strict_keys=False,
                 require_targets=True):
        self.h5_path = h5_path
        self.data_path = h5_path
        self.file_format = "h5"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.strict_keys = strict_keys
        self.require_targets = require_targets

        self.h5_file = None
        self.x_data = None
        self.y_data = None

        self._check_file()

    def _check_file(self):
        metadata = inspect_h5_file(
            self.h5_path,
            require_targets=self.require_targets,
        )

        if self.strict_keys:
            with h5py.File(self.h5_path, "r") as h5_file:
                keys = sorted(list(h5_file.keys()))
                expected = ["x", "y"] if self.require_targets else ["x"]
                if keys != expected:
                    raise KeyError(
                        "%s root keys must be %s, got %s"
                        % (self.h5_path, expected, keys)
                    )

        self.length = metadata["samples"]
        self.has_targets = metadata["has_targets"]
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"]

    def _open_file(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r")
            self.x_data = self.h5_file["x"]
            self.y_data = self.h5_file["y"] if self.has_targets else None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self._open_file()

        x = np.asarray(self.x_data[index])
        if self.has_targets:
            y = np.asarray(self.y_data[index])
        else:
            y = np.int64(0)

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            if np.asarray(y).shape:
                y = torch.from_numpy(np.asarray(y).copy())
            else:
                y = torch.tensor(y)

        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)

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
    """Read a parquet file with UniFault-style samples/labels columns."""

    def __init__(self, parquet_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, strict_keys=False,
                 require_targets=True):
        self.parquet_path = parquet_path
        self.data_path = parquet_path
        self.file_format = "parquet"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.strict_keys = strict_keys
        self.require_targets = require_targets

        self.samples = None
        self.labels = None

        self._load_data()

    def _load_data(self):
        metadata = inspect_parquet_file(
            self.parquet_path,
            require_targets=self.require_targets,
        )

        table = pq.read_table(self.parquet_path)
        self.samples = table["samples"].to_pylist()
        self.has_targets = "labels" in table.column_names
        self.labels = table["labels"].to_pylist() if self.has_targets else None

        self.length = metadata["samples"]
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        x = np.asarray(self.samples[index])
        if self.has_targets:
            y = np.asarray(self.labels[index])
        else:
            y = np.int64(0)

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            if np.asarray(y).shape:
                y = torch.from_numpy(np.asarray(y).copy())
            else:
                y = torch.tensor(y)

        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)

        if self.return_index:
            return x, y, index
        return x, y

    def close(self):
        return None


def build_dataset(data_path, **dataset_kwargs):
    file_format = _get_file_format(data_path)
    if file_format == "h5":
        return H5Dataset(data_path, **dataset_kwargs)
    return ParquetDataset(data_path, **dataset_kwargs)


class MultiFileDataset(Dataset):
    """Combine several H5/parquet files into one dataset."""

    def __init__(self, data_paths, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, strict_keys=False,
                 check_same_shape=True, require_targets=True):
        if len(data_paths) == 0:
            raise ValueError("data_paths is empty")

        self.file_paths = list(data_paths)
        self.return_index = return_index
        self.datasets = []
        self.lengths = []
        self.cum_lengths = []
        self.length = 0

        for data_path in self.file_paths:
            dataset = build_dataset(
                data_path,
                transform=transform,
                target_transform=target_transform,
                as_tensor=as_tensor,
                return_index=False,
                strict_keys=strict_keys,
                require_targets=require_targets,
            )
            self.datasets.append(dataset)
            self.lengths.append(len(dataset))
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
                raise ValueError(
                    "x_shape mismatch: %s vs %s"
                    % (dataset.x_shape, self.x_shape)
                )
            if dataset.y_shape != self.y_shape:
                raise ValueError(
                    "y_shape mismatch: %s vs %s"
                    % (dataset.y_shape, self.y_shape)
                )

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
        x, y = self.datasets[dataset_id][local_index]

        if self.return_index:
            return x, y, index
        return x, y

    def close(self):
        for dataset in self.datasets:
            dataset.close()


class MultiH5Dataset(MultiFileDataset):
    """Backward-compatible alias for multi-file H5 loading."""

    def __init__(self, h5_paths, **kwargs):
        super().__init__(h5_paths, **kwargs)
        self.h5_paths = list(h5_paths)


class MultiParquetDataset(MultiFileDataset):
    def __init__(self, parquet_paths, **kwargs):
        super().__init__(parquet_paths, **kwargs)
        self.parquet_paths = list(parquet_paths)


def dataset_file_paths(dataset):
    if hasattr(dataset, "file_paths"):
        return list(dataset.file_paths)
    if hasattr(dataset, "h5_paths"):
        return list(dataset.h5_paths)
    if hasattr(dataset, "parquet_paths"):
        return list(dataset.parquet_paths)
    if hasattr(dataset, "data_path"):
        return [dataset.data_path]
    if hasattr(dataset, "h5_path"):
        return [dataset.h5_path]
    if hasattr(dataset, "parquet_path"):
        return [dataset.parquet_path]
    raise TypeError("Unsupported dataset type: %s" % type(dataset).__name__)


def build_file_dataloader(data_path, batch_size=64, shuffle=False, num_workers=0,
                          drop_last=False, pin_memory=False, **dataset_kwargs):
    check_same_shape = dataset_kwargs.pop("check_same_shape", True)
    if isinstance(data_path, (list, tuple)):
        dataset = MultiFileDataset(
            data_path,
            check_same_shape=check_same_shape,
            **dataset_kwargs
        )
    else:
        dataset = build_dataset(data_path, **dataset_kwargs)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )


def build_h5_dataloader(h5_path, batch_size=64, shuffle=False, num_workers=0,
                        drop_last=False, pin_memory=False, **dataset_kwargs):
    return build_file_dataloader(
        h5_path,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        **dataset_kwargs
    )


def build_parquet_dataloader(parquet_path, batch_size=64, shuffle=False,
                             num_workers=0, drop_last=False, pin_memory=False,
                             **dataset_kwargs):
    return build_file_dataloader(
        parquet_path,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        **dataset_kwargs
    )


def build_h5_dataloaders(data_dir, split_files=None, batch_size=64,
                         num_workers=0, pin_memory=False, drop_last=False,
                         **dataset_kwargs):
    if split_files is None:
        split_files = DEFAULT_SPLIT_FILES

    if not isinstance(data_dir, (list, tuple)):
        data_dirs = [data_dir]
    else:
        data_dirs = data_dir

    dataloaders = {}

    for split, file_name in split_files.items():
        if not file_name:
            continue

        h5_paths = []
        for one_data_dir in data_dirs:
            h5_path = os.path.join(one_data_dir, file_name)
            if os.path.isfile(h5_path):
                h5_paths.append(h5_path)

        if len(h5_paths) == 0:
            continue

        dataloaders[split] = build_h5_dataloader(
            h5_paths,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            **dataset_kwargs
        )

    if len(dataloaders) == 0:
        raise IOError("No h5 files found in: %s" % str(data_dir))

    return dataloaders
