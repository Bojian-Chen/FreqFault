import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.nn import Parameter


class ConvQuadraticOperation(nn.Module):
    """Quadratic convolution used by the BearingGearboxFM QCNN baseline."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        bias=True,
    ):
        super().__init__()
        self.stride = int(stride)
        self.padding = int(padding)
        weight_shape = (
            int(out_channels),
            int(in_channels),
            int(kernel_size),
        )
        self.weight_r = Parameter(torch.empty(weight_shape))
        self.weight_g = Parameter(torch.empty(weight_shape))
        self.weight_b = Parameter(torch.empty(weight_shape))

        if bias:
            self.bias_r = Parameter(torch.empty(int(out_channels)))
            self.bias_g = Parameter(torch.empty(int(out_channels)))
            self.bias_b = Parameter(torch.empty(int(out_channels)))
        else:
            self.register_parameter("bias_r", None)
            self.register_parameter("bias_g", None)
            self.register_parameter("bias_b", None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight_r, a=math.sqrt(5))
        init.constant_(self.weight_g, 0)
        init.constant_(self.weight_b, 0)
        if self.bias_r is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight_r)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias_r, -bound, bound)
            init.constant_(self.bias_g, 1)
            init.constant_(self.bias_b, 0)

    def forward(self, x):
        linear = F.conv1d(
            x,
            self.weight_r,
            self.bias_r,
            self.stride,
            self.padding,
        )
        gate = F.conv1d(
            x,
            self.weight_g,
            self.bias_g,
            self.stride,
            self.padding,
        )
        quadratic = F.conv1d(
            x.square(),
            self.weight_b,
            self.bias_b,
            self.stride,
            self.padding,
        )
        return linear * gate + quadratic


def _conv_block(
    convolution,
    in_channels,
    out_channels,
    kernel_size,
    stride,
    padding,
):
    return nn.Sequential(
        convolution(
            int(in_channels),
            int(out_channels),
            int(kernel_size),
            int(stride),
            int(padding),
        ),
        nn.BatchNorm1d(int(out_channels)),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),
    )


class _ChannelMeanCNNBackbone(nn.Module):
    def __init__(self, args, feature_extractor):
        super().__init__()
        self.input_len = int(args.cnn_baseline_input_len)
        self.input_representation = str(
            getattr(args, "cnn_baseline_input_representation", "time")
        )
        self.embedding_dim = int(args.cnn_baseline_embedding_dim)
        self.num_classes = int(args.num_classes)
        self.feature_extractor = feature_extractor
        self.pool_bins = int(getattr(args, "cnn_baseline_pool_bins", 0))
        self.feature_pool = (
            nn.AdaptiveAvgPool1d(self.pool_bins)
            if self.pool_bins > 0
            else nn.Identity()
        )

        flattened_dim = self._infer_flattened_dim()
        self.feature_projector = nn.Sequential(
            nn.Linear(flattened_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Dropout(float(args.dropout)),
        )
        if self.num_classes > 0:
            self.head = nn.Linear(self.embedding_dim, self.num_classes)
        else:
            self.head = None

    def _infer_flattened_dim(self):
        was_training = self.feature_extractor.training
        self.feature_extractor.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.input_len)
            output = self.feature_extractor(dummy)
            output = self.feature_pool(output)
        self.feature_extractor.train(was_training)
        flattened_dim = int(output.flatten(start_dim=1).shape[1])
        if flattened_dim <= 0:
            raise ValueError(
                "CNN baseline input length %d produces no convolution features"
                % self.input_len
            )
        return flattened_dim

    def forward(self, x):
        if isinstance(x, dict):
            if self.input_representation != "global_fft":
                raise TypeError(
                    "CNN baseline received a dict for %s input"
                    % self.input_representation
                )
            x = x.get("freq_x")
            if x is None:
                raise KeyError("global_fft CNN input requires freq_x")
        if x.ndim != 3:
            raise ValueError(
                "CNN baseline expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        input_len = int(x.shape[-1])
        if self.input_representation == "time":
            if input_len != self.input_len:
                raise ValueError(
                    "CNN baseline input length is %d, but model was built for %d"
                    % (input_len, self.input_len)
                )
        elif input_len < self.input_len:
            x = F.pad(x, (0, self.input_len - input_len))
        elif input_len > self.input_len:
            x = x[..., :self.input_len]
        batch_size, num_channels, seq_len = x.shape
        x = x.reshape(batch_size * num_channels, 1, seq_len)
        x = self.feature_extractor(x)
        x = self.feature_pool(x).flatten(start_dim=1)
        x = self.feature_projector(x)
        x = x.view(batch_size, num_channels, self.embedding_dim)
        return x.mean(dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, x):
        return self.predict(self.forward(x))


class WDCNNBackbone(_ChannelMeanCNNBackbone):
    """WDCNN from BearingGearboxFM-dev/models/WDCNN.py."""

    def __init__(self, args):
        feature_extractor = nn.Sequential(
            _conv_block(nn.Conv1d, 1, 16, 64, 16, 24),
            _conv_block(nn.Conv1d, 16, 32, 3, 1, 1),
            _conv_block(nn.Conv1d, 32, 64, 3, 1, 1),
            _conv_block(nn.Conv1d, 64, 64, 3, 1, 1),
            _conv_block(nn.Conv1d, 64, 64, 3, 1, 0),
        )
        super().__init__(args, feature_extractor)


class SimpleCNNBackbone(_ChannelMeanCNNBackbone):
    """Small ordinary Conv1d baseline for input-processing comparisons."""

    def __init__(self, args):
        feature_extractor = nn.Sequential(
            _conv_block(nn.Conv1d, 1, 16, 7, 2, 3),
            _conv_block(nn.Conv1d, 16, 32, 5, 2, 2),
            _conv_block(nn.Conv1d, 32, 64, 3, 2, 1),
        )
        super().__init__(args, feature_extractor)


class QCNNBackbone(_ChannelMeanCNNBackbone):
    """QCNN from BearingGearboxFM-dev/models/QCNN.py."""

    def __init__(self, args):
        feature_extractor = nn.Sequential(
            _conv_block(ConvQuadraticOperation, 1, 16, 64, 8, 28),
            _conv_block(ConvQuadraticOperation, 16, 32, 3, 1, 1),
            _conv_block(ConvQuadraticOperation, 32, 64, 3, 1, 1),
            _conv_block(ConvQuadraticOperation, 64, 64, 3, 1, 1),
            _conv_block(ConvQuadraticOperation, 64, 64, 3, 1, 1),
            _conv_block(ConvQuadraticOperation, 64, 64, 3, 1, 0),
        )
        super().__init__(args, feature_extractor)
