import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import Dataset


DEFAULT_SPLIT_FILES = {
    "train": "train.h5",
    "val": "val.h5",
    "test": "test.h5",
}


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
            raise ValueError("Expected one sample with shape [L, C] or [C, L], got %s"
                             % (tuple(x.shape),))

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


class H5Dataset(Dataset):
    """Read an H5 file with root datasets x and y."""

    def __init__(self, h5_path, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, strict_keys=False):
        self.h5_path = h5_path
        self.transform = transform
        self.target_transform = target_transform
        self.as_tensor = as_tensor
        self.return_index = return_index
        self.strict_keys = strict_keys

        self.h5_file = None
        self.x_data = None
        self.y_data = None

        self._check_file()

    def _check_file(self):
        if not os.path.isfile(self.h5_path):
            raise IOError("HDF5 file not found: %s" % self.h5_path)

        h5_file = h5py.File(self.h5_path, "r")
        try:
            keys = sorted(list(h5_file.keys()))

            if "x" not in keys or "y" not in keys:
                raise KeyError("%s must contain root keys x and y, got %s"
                               % (self.h5_path, keys))

            if self.strict_keys and keys != ["x", "y"]:
                raise KeyError("%s root keys must be ['x', 'y'], got %s"
                               % (self.h5_path, keys))

            if h5_file["x"].shape[0] != h5_file["y"].shape[0]:
                raise ValueError("x and y must have the same length: %s vs %s"
                                 % (h5_file["x"].shape[0],
                                    h5_file["y"].shape[0]))

            self.length = int(h5_file["x"].shape[0])
            self.x_shape = h5_file["x"].shape[1:]
            self.y_shape = h5_file["y"].shape[1:]
            self.x_dtype = str(h5_file["x"].dtype)
            self.y_dtype = str(h5_file["y"].dtype)
        finally:
            h5_file.close()

    def _open_file(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r")
            self.x_data = self.h5_file["x"]
            self.y_data = self.h5_file["y"]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self._open_file()

        x = np.asarray(self.x_data[index])
        y = np.asarray(self.y_data[index])

        if self.as_tensor:
            x = torch.from_numpy(x.copy())
            if y.shape:
                y = torch.from_numpy(y.copy())
            else:
                y = torch.from_numpy(np.asarray([y]).copy())[0]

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


class MultiH5Dataset(Dataset):
    """Combine several x/y H5 files into one dataset."""

    def __init__(self, h5_paths, transform=None, target_transform=None,
                 as_tensor=True, return_index=False, strict_keys=False,
                 check_same_shape=True):
        if len(h5_paths) == 0:
            raise ValueError("h5_paths is empty")

        self.h5_paths = list(h5_paths)
        self.return_index = return_index
        self.datasets = []
        self.lengths = []
        self.cum_lengths = []
        self.length = 0

        for h5_path in self.h5_paths:
            dataset = H5Dataset(
                h5_path,
                transform=transform,
                target_transform=target_transform,
                as_tensor=as_tensor,
                return_index=False,
                strict_keys=strict_keys,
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
                raise ValueError("x_shape mismatch: %s vs %s"
                                 % (dataset.x_shape, self.x_shape))
            if dataset.y_shape != self.y_shape:
                raise ValueError("y_shape mismatch: %s vs %s"
                                 % (dataset.y_shape, self.y_shape))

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


def build_h5_dataloader(h5_path, batch_size=64, shuffle=False, num_workers=0,
                        drop_last=False, pin_memory=False, **dataset_kwargs):
    check_same_shape = dataset_kwargs.pop("check_same_shape", True)
    if isinstance(h5_path, (list, tuple)):
        dataset = MultiH5Dataset(
            h5_path,
            check_same_shape=check_same_shape,
            **dataset_kwargs
        )
    else:
        dataset = H5Dataset(h5_path, **dataset_kwargs)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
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
