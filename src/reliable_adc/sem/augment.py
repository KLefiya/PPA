"""On-device input encoding and augmentation for grayscale SEM images."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from reliable_adc.sem.models import IMAGENET_MEAN, IMAGENET_STD
from reliable_adc.training.data import random_dihedral


def to_input(x: torch.Tensor, size: int) -> torch.Tensor:
    """``(B, H, W)`` uint8 -> ``(B, 3, size, size)`` ImageNet-normalised float."""
    f = x.float().div(255.0).unsqueeze(1)
    if f.shape[-1] != size or f.shape[-2] != size:
        f = F.interpolate(
            f, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )
    f = f.expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=f.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=f.device).view(1, 3, 1, 1)
    return (f - mean) / std


def augment(x: torch.Tensor, generator: torch.Generator, strength: float = 1.0) -> torch.Tensor:
    """D4 symmetry, brightness/contrast jitter and sensor noise on a uint8 batch.

    Review SEM images have no preferred orientation, so all 8 rotations and flips are
    label-preserving. Jitter and noise imitate tool-to-tool imaging differences.
    """
    x = random_dihedral(x, generator)
    b = x.shape[0]

    def u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(b, 1, 1, generator=generator).to(x.device)
        return lo + (hi - lo) * r

    f = x.float()
    mean = f.mean(dim=(1, 2), keepdim=True)
    f = (
        (f - mean) * u(1 - 0.3 * strength, 1 + 0.3 * strength)
        + mean
        + u(-20 * strength, 20 * strength)
    )
    sigma = u(0, 8 * strength)
    noise = torch.randn(f.shape, generator=generator).to(x.device)
    f = f + sigma * noise
    return f.clamp(0, 255).round().to(torch.uint8)
