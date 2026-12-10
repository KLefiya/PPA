"""ResNet backbones adapted to small categorical wafer maps."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision.models import resnet18, resnet34

_BACKBONES = {"resnet18": resnet18, "resnet34": resnet34}


class WaferResNet(nn.Module):
    """ResNet with a CIFAR-style stem and an optional dropout head.

    A 64x64 map is small, so the ImageNet stem (7x7 stride-2 conv + max-pool) would
    shrink it to 16x16 before the first residual block. The stem here is one 3x3
    stride-1 conv without pooling. Dropout before the classifier is off by default;
    it is there so that MC dropout can be evaluated in M2 without a new architecture.
    """

    def __init__(
        self,
        n_classes: int,
        in_channels: int = 3,
        arch: str = "resnet18",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if arch not in _BACKBONES:
            raise ValueError(f"unknown arch {arch!r}; choose from {sorted(_BACKBONES)}")
        net = _BACKBONES[arch](weights=None)
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        n_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(n_features, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate-layer embedding (used later for Mahalanobis / kNN novelty scores)."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.features(x)))


def build_model(cfg: dict[str, Any], n_classes: int) -> WaferResNet:
    return WaferResNet(
        n_classes=n_classes,
        in_channels=3,
        arch=cfg.get("arch", "resnet18"),
        dropout=float(cfg.get("dropout", 0.0)),
    )
