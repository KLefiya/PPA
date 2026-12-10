"""Losses for a heavily imbalanced label distribution.

In WM-811K about 85% of labelled wafers are ``none`` and Near-full has 149 wafers,
so plain cross-entropy mostly learns the majority class. Three standard remedies are
compared:

* ``weighted_ce``: cross-entropy with class weights ``(1 / n_c) ** power``,
  normalised to mean 1 (``power=0.5`` is the milder square-root weighting).
* ``focal``: down-weights well-classified examples (Lin et al., 2017).
* ``logit_adjusted``: adds ``tau * log(prior)`` to the logits during training only
  (Menon et al., 2021), which targets balanced error without reweighting samples.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

LOSSES = ("ce", "weighted_ce", "focal", "logit_adjusted")


class FocalLoss(nn.Module):
    weight: torch.Tensor | None

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1).gather(1, target[:, None]).squeeze(1)
        loss = -((1 - log_p.exp()) ** self.gamma) * log_p
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


class LogitAdjustedLoss(nn.Module):
    adjust: torch.Tensor

    def __init__(self, prior: torch.Tensor, tau: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("adjust", tau * torch.log(prior.clamp_min(1e-12)))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjust, target)


def class_weights(counts: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """``(1 / n_c) ** power`` normalised to mean 1 over classes present in training."""
    present = counts > 0
    w = torch.zeros_like(counts, dtype=torch.float32)
    w[present] = counts[present].float().pow(-power)
    w[present] = w[present] / w[present].mean()
    return w


def build_loss(cfg: dict[str, Any], train_counts: torch.Tensor) -> nn.Module:
    name = cfg.get("name", "ce")
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights(train_counts, float(cfg.get("power", 1.0))))
    if name == "focal":
        weight = class_weights(train_counts, float(cfg["power"])) if "power" in cfg else None
        return FocalLoss(gamma=float(cfg.get("gamma", 2.0)), weight=weight)
    if name == "logit_adjusted":
        prior = train_counts.float() / train_counts.sum()
        return LogitAdjustedLoss(prior, tau=float(cfg.get("tau", 1.0)))
    raise ValueError(f"unknown loss {name!r}; choose from {LOSSES}")
