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


SUPPORTED_SPLIT_EXTENSIONS = (".h5", ".parquet")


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
    def __init__(self, eps=1e-6):
        self.eps = float(eps)

    def __call__(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / std.clamp_min(self.eps)


class DummyTarget:
    def __init__(self, value=0):
        self.value = int(value)

    def __call__(self, _):
        return torch.tensor(self.value, dtype=torch.long)


def build_transform(normalize_per_sample=True, augment=False,
                    jitter_std=0.01, scale_std=0.1, shift_ratio=0.05,
                    augment_probability=0.5, target_seq_len=0,
                    augment_methods=None):
    transforms = [ToChannelFirst(), ResampleLength(target_seq_len)]
    methods = list(augment_methods or [])
    if augment and methods:
        transforms.append(TimeSeriesAugment(
            methods=methods,
            jitter_std=jitter_std,
            scale_std=scale_std,
            shift_ratio=shift_ratio,
            probability=augment_probability,
        ))
    if normalize_per_sample:
        transforms.append(PerSampleNormalize())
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
    table = pq.read_table(data_path, columns=["labels"])
    return np.asarray(table["labels"].to_pylist())


def infer_num_classes_from_file(data_path):
    metadata = inspect_data_file(data_path, require_targets=False)
    if not metadata["has_targets"]:
        return 0

    labels = _labels_to_class_indices(_load_labels(data_path))
    if labels.size == 0:
        return 0
    return int(labels.max()) + 1


class H5Dataset(Dataset):
    def __init__(self, h5_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, require_targets=True):
        metadata = inspect_h5_file(h5_path, require_targets=require_targets)
        self.data_path = h5_path
        self.file_format = "h5"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.require_targets = require_targets
        self.length = metadata["samples"]
        self.has_targets = metadata["has_targets"]
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"]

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

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            y = torch.from_numpy(np.asarray(y).copy()) if np.asarray(y).shape else torch.tensor(y)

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
    def __init__(self, parquet_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, require_targets=True):
        metadata = inspect_parquet_file(parquet_path, require_targets=require_targets)
        self.data_path = parquet_path
        self.file_format = "parquet"
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.require_targets = require_targets
        self.length = metadata["samples"]
        self.has_targets = metadata["has_targets"]
        self.x_shape = metadata["x_shape"][1:]
        self.y_shape = metadata["y_shape"][1:] if self.has_targets else ()
        self.x_dtype = metadata["x_dtype"]
        self.y_dtype = metadata["y_dtype"]

        _require_pyarrow()
        table = pq.read_table(parquet_path)
        self.samples = table["samples"].to_pylist()
        self.labels = table["labels"].to_pylist() if self.has_targets else None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        x = np.asarray(self.samples[index])
        y = np.asarray(self.labels[index]) if self.has_targets else np.int64(0)

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            y = torch.from_numpy(np.asarray(y).copy()) if np.asarray(y).shape else torch.tensor(y)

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
    if _get_file_format(data_path) == "h5":
        return H5Dataset(data_path, **dataset_kwargs)
    return ParquetDataset(data_path, **dataset_kwargs)


class MultiFileDataset(Dataset):
    def __init__(self, data_paths, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, check_same_shape=True,
                 require_targets=True):
        if len(data_paths) == 0:
            raise ValueError("data_paths is empty")

        self.file_paths = list(data_paths)
        self.return_index = return_index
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
                require_targets=require_targets,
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
        x, y = self.datasets[dataset_id][local_index]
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


def build_file_dataloader(data_path, batch_size=64, shuffle=False, num_workers=0,
                          drop_last=False, pin_memory=False, persistent_workers=False,
                          **dataset_kwargs):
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
        persistent_workers=(persistent_workers and num_workers > 0),
    )
