"""Compare an aligned test image with its reference and extract defect candidates.

1. Normalise: light Gaussian denoising, then Otsu binarisation of each image, which
   removes gain/offset drift (DeepPCB images are two-level: copper and substrate).
2. Tolerant difference: a test pixel is "extra" only if no reference copper lies
   within ``tolerance`` pixels, and "missing" only if the reference is copper on the
   whole neighbourhood. Edges that moved by less than ``tolerance`` after registration
   therefore do not fire. This is the min/max-filter comparison used in die-to-die
   inspection.
3. Morphological opening removes isolated pixels; closing merges fragments of one
   defect; connected components smaller than ``min_area`` are dropped as nuisance.

Each candidate keeps its polarity (extra or missing material), which separates
spur/short/copper from open/mousebite/pin-hole without any learning.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    blur_sigma: float = 1.0
    tolerance: int = 1
    open_radius: int = 1
    close_radius: int = 2
    min_area: int = 20
    box_pad: int = 2


@dataclass
class Detections:
    boxes: np.ndarray  # (n, 4) x1, y1, x2, y2
    scores: np.ndarray  # (n,) component area in pixels
    polarity: np.ndarray  # (n,) +1 extra material, -1 missing material


def binarise(image: np.ndarray, blur_sigma: float) -> np.ndarray:
    smoothed = cv2.GaussianBlur(image, (0, 0), blur_sigma) if blur_sigma > 0 else image
    _, binary = cv2.threshold(smoothed, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def difference_masks(
    reference: np.ndarray, test: np.ndarray, tolerance: int
) -> tuple[np.ndarray, np.ndarray]:
    """Binary inputs -> ``(extra, missing)`` masks, tolerant to small edge shifts."""
    if tolerance > 0:
        k = _disk(tolerance)
        ref_max = cv2.dilate(reference, k)
        ref_min = cv2.erode(reference, k)
    else:
        ref_max = ref_min = reference
    extra = ((test == 1) & (ref_max == 0)).astype(np.uint8)
    missing = ((test == 0) & (ref_min == 1)).astype(np.uint8)
    return extra, missing


def _components(mask: np.ndarray, cfg: DetectorConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.open_radius > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disk(cfg.open_radius))
    if cfg.close_radius > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(cfg.close_radius))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes, areas = [], []
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < cfg.min_area:
            continue
        p = cfg.box_pad
        boxes.append(
            (max(x - p, 0), max(y - p, 0), min(x + bw - 1 + p, w - 1), min(y + bh - 1 + p, h - 1))
        )
        areas.append(area)
    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(areas, dtype=float)


def detect(
    reference: np.ndarray, test: np.ndarray, cfg: DetectorConfig | None = None
) -> Detections:
    """Defect candidates in reference coordinates; ``test`` must already be aligned."""
    cfg = cfg or DetectorConfig()
    extra, missing = difference_masks(
        binarise(reference, cfg.blur_sigma), binarise(test, cfg.blur_sigma), cfg.tolerance
    )
    b_extra, s_extra = _components(extra, cfg)
    b_missing, s_missing = _components(missing, cfg)
    return Detections(
        boxes=np.concatenate([b_extra, b_missing]),
        scores=np.concatenate([s_extra, s_missing]),
        polarity=np.concatenate([np.ones(len(b_extra), int), -np.ones(len(b_missing), int)]),
    )
