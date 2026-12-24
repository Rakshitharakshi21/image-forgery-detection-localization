"""ResNet-18 image-level forgery classifier.

This model ignores masks entirely and performs image-level classification only.
It returns raw logits so training can use BCEWithLogitsLoss safely.
"""

from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ForgeryClassifier(nn.Module):
    """Binary (or multi-output) image-level classifier backed by ResNet-18."""

    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes!r}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        weights = "DEFAULT" if pretrained else None
        self.backbone = tv_models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features  # 512 for ResNet-18
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        # Do not toggle train()/eval() inside __init__; caller controls mode.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accept [B, 3, H, W] images and return raw logits [B, num_classes]."""
        return self.backbone(x)

    @staticmethod
    def predict_proba(logits: torch.Tensor) -> torch.Tensor:
        """Convert raw logits to probabilities via sigmoid."""
        return torch.sigmoid(logits)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ForgeryClassifier":
        """Build a ForgeryClassifier from a loaded configs/model.yaml dictionary."""
        model_name = str(config.get("model_name", "resnet18")).lower()
        if model_name != "resnet18":
            raise ValueError(
                f"Unsupported model_name {model_name!r}; expected 'resnet18'."
            )
        return cls(
            num_classes=int(config["num_classes"]),
            pretrained=bool(config["pretrained"]),
            dropout=float(config["dropout"]),
        )

    def count_parameters(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
