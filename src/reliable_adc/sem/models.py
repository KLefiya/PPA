"""Backbones for SEM review images.

* ``dinov2_vits14``: DINOv2 ViT-S/14 (self-supervised on 142M natural images, via
  timm). Its frozen features are the few-shot baseline; fine-tuned, the main model.
* ``resnet50``: ImageNet-supervised CNN, the conventional transfer baseline.
* ``resnet18``: trained from scratch, to show what pre-training buys.

Every model exposes ``features(x)`` (the embedding the linear probe, kNN and
Mahalanobis novelty scores use) and ``forward(x)`` (class logits).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

ARCHS = ("dinov2_vits14", "resnet50", "resnet18")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SemClassifier(nn.Module):
    def __init__(
        self, backbone: nn.Module, n_features: int, n_classes: int, dropout: float
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(n_features, n_classes)
        self.n_features = n_features

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.features(x)))


def build_backbone(arch: str, pretrained: bool, image_size: int) -> tuple[nn.Module, int]:
    if arch == "dinov2_vits14":
        import timm

        net = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=pretrained,
            num_classes=0,
            img_size=image_size,
        )
        return net, int(getattr(net, "num_features"))  # noqa: B009
    if arch in ("resnet50", "resnet18"):
        from torchvision import models

        if arch == "resnet50":
            net = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            )
        else:
            net = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        n = net.fc.in_features
        net.fc = nn.Identity()
        return net, n
    raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")


def build_sem_model(cfg: dict[str, Any], n_classes: int, image_size: int) -> SemClassifier:
    backbone, n = build_backbone(cfg["arch"], bool(cfg.get("pretrained", True)), image_size)
    return SemClassifier(backbone, n, n_classes, float(cfg.get("dropout", 0.0)))


def param_groups(model: SemClassifier, lr: float, backbone_lr_mult: float) -> list[dict[str, Any]]:
    """Lower learning rate for a pre-trained backbone than for the new head."""
    return [
        {"params": list(model.backbone.parameters()), "lr": lr * backbone_lr_mult},
        {"params": list(model.head.parameters()), "lr": lr},
    ]
