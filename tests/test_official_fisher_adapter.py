import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from model.official_fisher import OfficialFISHERBackbone


class _FakeFISHER(nn.Module):
    def __init__(self, embed_dim=8, band_width=16, max_bands=4):
        super().__init__()
        self.cfg = SimpleNamespace(
            embed_dim=embed_dim,
            band_width=band_width,
            max_band_per_sample=max_bands,
            modalities=SimpleNamespace(
                image=SimpleNamespace(patch_size=16),
            ),
        )

    def extract_features(self, x):
        num_bands = x.size(-1) // self.cfg.band_width
        base = torch.arange(
            self.cfg.embed_dim,
            device=x.device,
            dtype=x.dtype,
        )
        return base.repeat(x.size(0), num_bands)


def _args(num_classes=0):
    return Namespace(
        window_seconds=1.0,
        fisher_stft_window_seconds=0.025,
        fisher_stft_hop_seconds=0.01,
        fisher_max_time_frames=1024,
        fisher_spec_mean=-3.017344307886898,
        fisher_spec_std=2.1531635155379805,
        fisher_hf_model="jiangab/FISHER-tiny-0723",
        fisher_freeze_backbone=True,
        num_classes=num_classes,
    )


class OfficialFISHERBackboneTest(unittest.TestCase):
    def test_extracts_fixed_width_features_from_variable_channel_batch(self):
        with mock.patch.object(
            OfficialFISHERBackbone,
            "_load_backbone",
            return_value=_FakeFISHER(),
        ):
            model = OfficialFISHERBackbone(_args())

        batch = {
            "time_x": torch.randn(2, 2, 2000),
            "time_mask": torch.ones(2, 2000, dtype=torch.bool),
            "raw_len": torch.tensor([2000, 2000]),
            "channel_count": torch.tensor([2, 1]),
        }

        features = model(batch)

        self.assertEqual(tuple(features.shape), (2, 8))

    def test_classify_uses_linear_head_when_num_classes_is_positive(self):
        with mock.patch.object(
            OfficialFISHERBackbone,
            "_load_backbone",
            return_value=_FakeFISHER(),
        ):
            model = OfficialFISHERBackbone(_args(num_classes=3))

        logits = model.classify(torch.randn(2, 1, 2000))

        self.assertEqual(tuple(logits.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
