"""Reference-free defect detection: a PatchCore-style patch memory (Roth et al., 2022).

Template comparison needs a registered golden image for every test image. PatchCore
needs only defect-free examples: it stores locally aggregated mid-level CNN features
of defect-free images in a memory bank, and scores each patch of a new image by the
distance to its nearest neighbour in the bank. On DeepPCB the defect-free examples
are the *templates* of the training pairs; test templates are never used.

1. **Embed**: ImageNet ResNet features from ``layer2`` and ``layer3`` (stride 8 and
   16), ``layer3`` upsampled to the ``layer2`` grid, each averaged over a 3 x 3
   neighbourhood, concatenated and reduced by a fixed random projection.
2. **Memory**: greedy k-centre coreset of the training patches, which keeps the
   bank small while covering every kind of patch it has seen.
3. **Score**: nearest-neighbour distance per patch, upsampled to the image and
   smoothed (sigma 4), giving an anomaly map.
4. **Detect**: threshold the map, connected components become boxes scored by
   their peak anomaly, so detections plug into the same evaluation as template
   comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PatchEmbedder(nn.Module):
    """``uint8 [N, H, W]`` grey images -> patch features ``[N, H/8, W/8, dim]``."""

    def __init__(
        self, arch: str = "wide_resnet50_2", pretrained: bool = True, dim: int = 256, seed: int = 0
    ) -> None:
        super().__init__()
        from torchvision import models

        if arch == "wide_resnet50_2":
            weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.wide_resnet50_2(weights=weights)
            channels = 512 + 1024
        elif arch == "resnet18":
            net = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
            channels = 128 + 256
        else:
            raise ValueError(f"unknown backbone {arch!r}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        g = torch.Generator().manual_seed(seed)
        # fixed Gaussian random projection (Johnson-Lindenstrauss), not trained
        self.dim = dim
        self.register_buffer("proj", torch.randn(channels, dim, generator=g) / dim**0.5)
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.float().div(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        x = (x - _MEAN.to(x.device)) / _STD.to(x.device)
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1).permute(0, 2, 3, 1)
        proj: torch.Tensor = self.proj  # type: ignore[assignment]
        return f @ proj


def greedy_coreset(features: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """Indices of ``n`` rows chosen by greedy k-centre (farthest-point) selection."""
    m = len(features)
    if n >= m:
        return torch.arange(m, device=features.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(m, (1,), generator=g))
    chosen = [first]
    dist = torch.cdist(features, features[first : first + 1]).squeeze(1)
    for _ in range(n - 1):
        nxt = int(torch.argmax(dist))
        chosen.append(nxt)
        dist = torch.minimum(dist, torch.cdist(features, features[nxt : nxt + 1]).squeeze(1))
    return torch.tensor(chosen, device=features.device)


@dataclass
class PatchCore:
    embedder: PatchEmbedder
    device: str = "cpu"
    bank: torch.Tensor | None = None
    smooth_sigma: float = 4.0

    def _embed(self, images: np.ndarray, batch: int) -> torch.Tensor:
        self.embedder.to(self.device)
        out = []
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.ascontiguousarray(images[i : i + batch])).to(self.device)
            out.append(self.embedder(x))
        return torch.cat(out)

    @property
    def n_bank(self) -> int:
        return 0 if self.bank is None else len(self.bank)

    def fit(
        self,
        normal: np.ndarray,
        coreset: int = 10000,
        presample: int = 200000,
        batch: int = 8,
        seed: int = 0,
    ) -> PatchCore:
        """Build the memory bank from defect-free ``uint8 [N, H, W]`` images.

        Patches are randomly pre-sampled per image while embedding (a full bank of
        640 px images would not fit in memory), then reduced by the greedy coreset.
        """
        g = torch.Generator(device="cpu").manual_seed(seed)
        per_image = max(1, presample // len(normal))
        kept = []
        for i in range(0, len(normal), batch):
            f = self._embed(normal[i : i + batch], batch)
            for fi in f.reshape(len(f), -1, self.embedder.dim):
                idx = torch.randperm(len(fi), generator=g)[:per_image].to(fi.device)
                kept.append(fi[idx])
        feats = torch.cat(kept)
        self.bank = feats[greedy_coreset(feats, coreset, seed)]
        return self

    @torch.no_grad()
    def score(self, images: np.ndarray, batch: int = 8, chunk: int = 4096) -> np.ndarray:
        """Anomaly maps ``float32 [N, H, W]`` (nearest-neighbour distance per pixel)."""
        if self.bank is None:
            raise RuntimeError("fit the memory bank first")
        h, w = images.shape[1:]
        maps = []
        for i in range(0, len(images), batch):
            f = self._embed(images[i : i + batch], batch)
            n, gh, gw, d = f.shape
            q = f.reshape(-1, d)
            nn_d = torch.cat(
                [
                    torch.cdist(q[j : j + chunk], self.bank).min(1).values
                    for j in range(0, len(q), chunk)
                ]
            )
            m = nn_d.reshape(n, 1, gh, gw)
            m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
            for a in m.cpu().numpy():
                maps.append(cv2.GaussianBlur(a, (0, 0), self.smooth_sigma))
        return np.stack(maps).astype(np.float32)


def detections_from_map(
    anomaly: np.ndarray, threshold: float, min_area: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Boxes ``(n, 4)`` x1, y1, x2, y2 of above-threshold regions and their peak scores."""
    mask = (anomaly >= threshold).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes, scores = [], []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        boxes.append((x, y, x + bw - 1, y + bh - 1))
        scores.append(float(anomaly[lab == i].max()))
    return np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)


def warp_boxes(boxes: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Axis-aligned boxes after a 2x3 affine map (bounding box of the moved corners)."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    x1, y1, x2, y2 = boxes.T
    corners = np.stack(
        [np.stack([x, y, np.ones_like(x)]) for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2))]
    )  # (4, 3, n)
    moved = np.einsum("ij,kjn->kin", m, corners)  # (4, 2, n)
    return np.stack(
        [moved[:, 0].min(0), moved[:, 1].min(0), moved[:, 0].max(0), moved[:, 1].max(0)], 1
    )
