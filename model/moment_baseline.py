import torch
import torch.nn as nn

from cli_args.moment_baseline import resolve_moment_hf_model


class MOMENTBackbone(nn.Module):
    """Adapter around the pretrained MOMENT embedding model."""

    def __init__(self, args):
        super().__init__()
        try:
            from momentfm import MOMENTPipeline
        except ImportError as exc:
            raise ImportError(
                "MOMENT requires momentfm. Install it in the active environment "
                "with `python -m pip install momentfm`."
            ) from exc

        self.input_len = int(args.moment_input_len)
        self.num_classes = int(args.num_classes)
        self.hf_model = resolve_moment_hf_model(
            args.model_size,
            args.moment_hf_model,
        )
        freeze_backbone = bool(args.moment_freeze_backbone)

        self.backbone = MOMENTPipeline.from_pretrained(
            self.hf_model,
            local_files_only=bool(args.moment_local_files_only),
            model_kwargs={
                "task_name": "embedding",
                "freeze_embedder": freeze_backbone,
                "freeze_encoder": freeze_backbone,
                "freeze_head": True,
                "enable_gradient_checkpointing": bool(
                    args.moment_gradient_checkpointing
                ),
            },
        )
        self.backbone.init()

        self.feature_dim = int(self.backbone.config.d_model)
        self.head = (
            nn.Linear(self.feature_dim, self.num_classes)
            if self.num_classes > 0
            else None
        )

    def forward(self, x):
        if isinstance(x, dict):
            x = x["time_x"]
        if x.ndim != 3:
            raise ValueError(
                "MOMENT expects input shape [B, C, L], got %s"
                % (tuple(x.shape),)
            )
        if int(x.shape[-1]) != self.input_len:
            raise ValueError(
                "MOMENT input length is %d, but model was built for %d"
                % (int(x.shape[-1]), self.input_len)
            )

        output = self.backbone(x_enc=x, reduction="mean")
        features = output.embeddings
        if features.ndim != 2:
            raise RuntimeError(
                "MOMENT mean-reduced embeddings must have shape [B, D], got %s"
                % (tuple(features.shape),)
            )
        return features

    def predict(self, features):
        if self.head is None:
            return features
        return self.head(features)

    def classify(self, x):
        return self.predict(self.forward(x))
