import torch
import torch.nn as nn


def _parse_int_list(value, name):
    if isinstance(value, (list, tuple)):
        values = [int(item) for item in value]
    else:
        values = [
            int(item.strip())
            for item in str(value).split(",")
            if item.strip()
        ]
    if not values or any(item <= 0 for item in values):
        raise ValueError("%s must contain positive integers" % name)
    return values


class ConvTokenBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                int(in_channels),
                int(out_channels),
                kernel_size=int(kernel_size),
                stride=int(stride),
                padding=int(kernel_size) // 2,
                bias=False,
            ),
            nn.BatchNorm1d(int(out_channels)),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class CTransformerBackbone(nn.Module):
    """Multi-layer CNN tokenizer followed by a Transformer encoder."""

    def __init__(self, args):
        super().__init__()
        self.input_len = int(args.c_transformer_input_len)
        self.d_model = int(args.c_transformer_d_model)
        self.num_classes = int(args.num_classes)

        channels = _parse_int_list(
            args.c_transformer_cnn_channels,
            "c_transformer_cnn_channels",
        )
        kernel_sizes = _parse_int_list(
            args.c_transformer_kernel_sizes,
            "c_transformer_kernel_sizes",
        )
        strides = _parse_int_list(
            args.c_transformer_strides,
            "c_transformer_strides",
        )
        if not (len(channels) == len(kernel_sizes) == len(strides)):
            raise ValueError(
                "C-Transformer CNN channels, kernel sizes, and strides must "
                "have the same number of entries"
            )

        blocks = []
        in_channels = 1
        for out_channels, kernel_size, stride in zip(
            channels,
            kernel_sizes,
            strides,
        ):
            blocks.append(
                ConvTokenBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                )
            )
            in_channels = out_channels
        self.cnn_tokenizer = nn.Sequential(*blocks)
        self.token_projection = (
            nn.Identity()
            if in_channels == self.d_model
            else nn.Conv1d(in_channels, self.d_model, kernel_size=1)
        )

        self.num_tokens = self._infer_num_tokens()
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_tokens, self.d_model)
        )
        self.pos_drop = nn.Dropout(float(args.dropout))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(args.c_transformer_heads),
            dim_feedforward=(
                int(args.c_transformer_ffn_multiplier) * self.d_model
            ),
            dropout=float(args.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(args.c_transformer_layers),
            norm=nn.LayerNorm(self.d_model),
        )
        self.feature_dropout = nn.Dropout(float(args.dropout))
        self.head = (
            nn.Linear(self.d_model, self.num_classes)
            if self.num_classes > 0
            else None
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _infer_num_tokens(self):
        was_training = self.cnn_tokenizer.training
        self.cnn_tokenizer.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.input_len)
            tokens = self.token_projection(self.cnn_tokenizer(dummy))
        self.cnn_tokenizer.train(was_training)
        num_tokens = int(tokens.shape[-1])
        if num_tokens <= 0:
            raise ValueError(
                "C-Transformer input length %d produces no CNN tokens"
                % self.input_len
            )
        return num_tokens

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(
                "C-Transformer expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        if int(x.shape[-1]) != self.input_len:
            raise ValueError(
                "C-Transformer input length is %d, but model was built for %d"
                % (int(x.shape[-1]), self.input_len)
            )

        batch_size, num_channels, seq_len = x.shape
        x = x.reshape(batch_size * num_channels, 1, seq_len)
        tokens = self.token_projection(self.cnn_tokenizer(x)).transpose(1, 2)
        tokens = self.pos_drop(tokens + self.pos_embed)
        features = self.encoder(tokens).mean(dim=1)
        features = features.view(batch_size, num_channels, self.d_model)
        return features.mean(dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(self.feature_dropout(features))

    def classify(self, x):
        return self.predict(self.forward(x))
