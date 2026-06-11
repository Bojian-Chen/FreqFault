import torch
import torch.nn as nn


class RandomPatchEmbedding(nn.Module):
    """Random patch embedding used by BearingGearboxFM's LSTM baseline."""

    def __init__(self, patch_len, num_patches, d_model):
        super().__init__()
        self.patch_len = int(patch_len)
        self.num_patches = int(num_patches)
        self.projector = nn.Sequential(
            nn.Linear(self.patch_len, int(d_model)),
            nn.SiLU(),
            nn.Linear(int(d_model), int(d_model)),
        )

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(
                "LSTM random patch embedding expects [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        batch_size, num_channels, seq_len = x.shape
        if self.patch_len > seq_len:
            repeats = (self.patch_len + seq_len - 1) // seq_len
            x = x.repeat(1, 1, repeats)
            seq_len = int(x.shape[-1])

        max_start = seq_len - self.patch_len
        starts = torch.randint(
            0,
            max_start + 1,
            (batch_size, self.num_patches),
            device=x.device,
        )
        offsets = torch.arange(self.patch_len, device=x.device)
        indices = starts.unsqueeze(-1) + offsets
        indices = indices.unsqueeze(2)

        patches = x.unsqueeze(1).expand(-1, self.num_patches, -1, -1)
        patches = patches.gather(
            3,
            indices.expand(-1, -1, num_channels, -1),
        )
        patches = patches.permute(0, 2, 1, 3).contiguous()
        return self.projector(patches)


class LSTMBaselineBackbone(nn.Module):
    """BearingGearboxFM random-patch LSTM supervised baseline."""

    def __init__(self, args):
        super().__init__()
        self.input_len = int(args.lstm_input_len)
        self.patch_len = int(args.lstm_patch_len)
        self.num_patches = int(args.lstm_num_patches)
        self.d_model = int(args.lstm_d_model)
        self.num_layers = int(args.lstm_layers)
        self.feature_dim = int(args.lstm_feature_dim)
        self.num_classes = int(args.num_classes)

        self.embedding = RandomPatchEmbedding(
            patch_len=self.patch_len,
            num_patches=self.num_patches,
            d_model=self.d_model,
        )
        self.encoder = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=(float(args.dropout) if self.num_layers > 1 else 0.0),
        )
        self.feature_projector = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(args.dropout)),
            nn.Linear(
                self.num_patches * self.d_model,
                self.feature_dim,
            ),
            nn.ReLU(),
        )
        self.classifier_dropout = nn.Dropout(float(args.dropout))
        if self.num_classes > 0:
            activation = (
                nn.GELU()
                if str(args.lstm_activation).lower() == "gelu"
                else nn.ReLU()
            )
            self.head = nn.Sequential(
                nn.Linear(self.feature_dim, int(args.lstm_head_hidden)),
                activation,
                nn.Linear(int(args.lstm_head_hidden), self.num_classes),
            )
        else:
            self.head = None

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(
                "LSTM baseline expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        if int(x.shape[-1]) != self.input_len:
            raise ValueError(
                "LSTM baseline input length is %d, but model was built for %d"
                % (int(x.shape[-1]), self.input_len)
            )

        tokens = self.embedding(x)
        batch_size, num_channels, _, _ = tokens.shape
        tokens = tokens.view(
            batch_size * num_channels,
            self.num_patches,
            self.d_model,
        )
        encoded, _ = self.encoder(tokens)
        features = self.feature_projector(encoded)
        features = features.view(batch_size, num_channels, self.feature_dim)
        return features.mean(dim=1)

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(self.classifier_dropout(features))

    def classify(self, x):
        return self.predict(self.forward(x))
