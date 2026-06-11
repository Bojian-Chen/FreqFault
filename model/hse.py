import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_unifault import scaling_with_jitter
from .model_unifault import Transformer_bkbone


class HSETokenizer(nn.Module):
    """Adapted HSE random time-channel patch tokenizer."""

    def __init__(
        self,
        patch_size_l,
        patch_size_c,
        num_patches,
        output_dim,
        window_seconds,
    ):
        super().__init__()
        self.patch_size_l = int(patch_size_l)
        self.patch_size_c = int(patch_size_c)
        self.num_patches = int(num_patches)
        self.output_dim = int(output_dim)
        self.window_seconds = float(window_seconds)

        patch_dim = self.patch_size_l * self.patch_size_c * 2
        self.linear1 = nn.Linear(patch_dim, self.output_dim)
        self.linear2 = nn.Linear(self.output_dim, self.output_dim)

    @staticmethod
    def _repeat_to_length(x, target_length, dim):
        current_length = int(x.shape[dim])
        if current_length >= target_length:
            return x
        repeats = (target_length + current_length - 1) // current_length
        repeat_shape = [1] * x.ndim
        repeat_shape[dim] = repeats
        return x.repeat(*repeat_shape)

    def forward(self, x, time_mask=None, channel_count=None):
        if x.ndim != 3:
            raise ValueError(
                "HSE tokenizer expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        batch_size, padded_channels, padded_len = x.shape
        if time_mask is None:
            valid_lengths = torch.full(
                (batch_size,),
                padded_len,
                device=x.device,
                dtype=torch.long,
            )
        else:
            valid_lengths = time_mask.to(
                device=x.device,
                dtype=torch.long,
            ).sum(dim=1)
        if channel_count is None:
            valid_channels = torch.full(
                (batch_size,),
                padded_channels,
                device=x.device,
                dtype=torch.long,
            )
        else:
            valid_channels = channel_count.to(
                device=x.device,
                dtype=torch.long,
            ).view(-1)

        batch_patches = []
        offsets_l = torch.arange(self.patch_size_l, device=x.device)
        offsets_c = torch.arange(self.patch_size_c, device=x.device)
        for batch_id in range(batch_size):
            sample_len = int(valid_lengths[batch_id].item())
            sample_channels = int(valid_channels[batch_id].item())
            if sample_len <= 0 or sample_channels <= 0:
                raise ValueError("HSE received an empty time or channel axis")

            sample = x[
                batch_id,
                :sample_channels,
                :sample_len,
            ].transpose(0, 1).contiguous()
            time_values = torch.arange(
                sample_len,
                device=x.device,
                dtype=x.dtype,
            ) * (self.window_seconds / sample_len)

            sample = self._repeat_to_length(
                sample,
                self.patch_size_l,
                dim=0,
            )
            sample = self._repeat_to_length(
                sample,
                self.patch_size_c,
                dim=1,
            )
            time_values = self._repeat_to_length(
                time_values,
                self.patch_size_l,
                dim=0,
            )
            sample_len = int(sample.shape[0])
            sample_channels = int(sample.shape[1])

            start_l = torch.randint(
                0,
                sample_len - self.patch_size_l + 1,
                (self.num_patches,),
                device=x.device,
            )
            start_c = torch.randint(
                0,
                sample_channels - self.patch_size_c + 1,
                (self.num_patches,),
                device=x.device,
            )
            indices_l = start_l.unsqueeze(-1) + offsets_l
            indices_c = start_c.unsqueeze(-1) + offsets_c
            patches = sample[
                indices_l.unsqueeze(-1),
                indices_c.unsqueeze(-2),
            ]
            patch_times = time_values[indices_l].unsqueeze(-1).expand(
                -1,
                -1,
                self.patch_size_c,
            )
            patches = torch.cat([patches, patch_times], dim=-1)
            batch_patches.append(patches.flatten(start_dim=1))

        patches = torch.stack(batch_patches, dim=0)
        return self.linear2(F.silu(self.linear1(patches)))


class HSEBackbone(Transformer_bkbone):
    """UniFault backbone with PatchEmbed replaced by HSETokenizer."""

    def __init__(self, args):
        backbone_args = copy.copy(args)
        backbone_args.seq_len = int(args.unifault_patch_size)
        super().__init__(backbone_args)
        self.args = args
        # HSE fuses input channels inside each token, so UniFault sees one
        # token stream rather than one independent stream per input channel.
        self.num_channels = 1
        self.patch_embed = HSETokenizer(
            patch_size_l=args.hse_patch_size_l,
            patch_size_c=args.hse_patch_size_c,
            num_patches=args.hse_num_patches,
            output_dim=self.embed_dim,
            window_seconds=args.window_seconds,
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches, self.embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def cl_pretrain(self, x):
        if isinstance(x, dict):
            original_view = x
            augmented_view = dict(x)
            augmented_view["time_x"] = scaling_with_jitter(
                x["time_x"],
                sigma=0.2,
            )
        else:
            original_view = x
            augmented_view = scaling_with_jitter(x, sigma=0.2)

        features1 = self.forward(original_view)
        features2 = self.forward(augmented_view)
        z1 = self.predict(features1)
        z2 = self.predict(features2)
        return F.normalize(z1, dim=1), F.normalize(z2, dim=1)
