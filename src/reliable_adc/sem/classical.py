"""Classical SEM defect pipeline: denoise, normalise background, segment, describe.

1. **Denoise** with non-local means (keeps edges, unlike a Gaussian), then
2. **flatten the background**: subtract a heavy Gaussian blur, so charging and
   brightness gradients across the field of view do not shift the threshold;
3. **segment** the absolute residual with Otsu, clean it with opening and closing,
   and keep the connected component closest to the image centre (review images are
   centred on the defect);
4. **describe** the region (area, shape, contrast, Hu moments) and the whole image
   (GLCM texture, LBP histogram, intensity statistics).

The same mask is the threshold-segmentation baseline that the U-Net is compared
against on Carinthia-S. Feature extraction mirrors ``cpp/`` (C++/OpenCV), which is
checked against this module for agreement.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops

DENOISERS = ("nlm", "bilateral", "median")


@dataclass(frozen=True)
class ClassicalConfig:
    denoiser: str = "nlm"
    nlm_h: float = 10.0
    nlm_template: int = 7
    nlm_search: int = 21
    background_sigma: float = 25.0
    open_radius: int = 2
    close_radius: int = 3
    min_area: int = 30


# Denoising is about 95% of the pipeline's time (NLM with a 21 px search window).
# Cheaper settings, compared on Dice and latency by scripts/classical_speed_sweep.py;
# the C++ twin (cpp/include/sem/classical.hpp) carries the same table.
PRESETS: dict[str, ClassicalConfig] = {
    "nlm": ClassicalConfig(),
    "nlm_s11": ClassicalConfig(nlm_search=11),
    "nlm_t5s11": ClassicalConfig(nlm_template=5, nlm_search=11),
    "nlm_t3s7": ClassicalConfig(nlm_template=3, nlm_search=7),
    "bilateral": ClassicalConfig(denoiser="bilateral"),
    "median": ClassicalConfig(denoiser="median"),
}


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def denoise(image: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    if cfg.denoiser == "nlm":
        return cv2.fastNlMeansDenoising(
            image,
            None,
            h=cfg.nlm_h,
            templateWindowSize=cfg.nlm_template,
            searchWindowSize=cfg.nlm_search,
        )
    if cfg.denoiser == "bilateral":
        return cv2.bilateralFilter(image, 7, 30.0, 5.0)
    if cfg.denoiser == "median":
        return cv2.medianBlur(image, 5)
    raise ValueError(f"unknown denoiser {cfg.denoiser!r}; expected one of {DENOISERS}")


def flatten(image: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    """Denoised image minus its smooth background, as float32 (signed residual)."""
    den = denoise(image, cfg)
    den_f = den.astype(np.float32)
    background = cv2.GaussianBlur(den_f, (0, 0), cfg.background_sigma)
    return den_f - background


def segment(image: np.ndarray, cfg: ClassicalConfig | None = None) -> np.ndarray:
    """Binary ``uint8`` mask of the defect closest to the centre (empty if none)."""
    cfg = cfg or ClassicalConfig()
    residual = np.abs(flatten(image, cfg))
    # dtype=CV_8U rounds like the C++ twin (cpp/src/classical.cpp); astype would truncate.
    scaled = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    _, mask = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disk(cfg.open_radius))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(cfg.close_radius))
    n, lab, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    best, best_d = 0, np.inf
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cfg.min_area:
            continue
        d = float(np.hypot(centroids[i, 0] - (w - 1) / 2, centroids[i, 1] - (h - 1) / 2))
        if d < best_d:
            best, best_d = i, d
    return (lab == best).astype(np.uint8) if best else np.zeros_like(mask)


REGION_FEATURES = (
    "found",
    "area_frac",
    "perimeter_norm",
    "eccentricity",
    "solidity",
    "extent",
    "major_axis_norm",
    "minor_axis_norm",
    "orientation_abs",
    "centre_dist_norm",
    "mean_in",
    "std_in",
    "mean_out",
    "contrast",
    *(f"hu{i}" for i in range(7)),
)
TEXTURE_FEATURES = (
    "img_mean",
    "img_std",
    "img_p5",
    "img_p95",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    *(f"lbp{i}" for i in range(10)),
)
FEATURE_NAMES = REGION_FEATURES + TEXTURE_FEATURES


def region_features(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    diag = float(np.hypot(h, w))
    if mask.sum() == 0:
        out = np.zeros(len(REGION_FEATURES))
        out[REGION_FEATURES.index("mean_out")] = image.mean()
        return out
    p = regionprops(mask.astype(np.uint8), intensity_image=image)[0]
    inside = image[mask > 0].astype(float)
    outside = image[mask == 0].astype(float)
    mean_out = outside.mean() if outside.size else 0.0
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    cy, cx = p.centroid
    return np.array(
        [
            1.0,
            p.area / (h * w),
            p.perimeter / diag,
            p.eccentricity,
            p.solidity,
            p.extent,
            p.axis_major_length / diag,
            p.axis_minor_length / diag,
            abs(p.orientation),
            np.hypot(cx - (w - 1) / 2, cy - (h - 1) / 2) / diag,
            inside.mean(),
            inside.std(),
            mean_out,
            inside.mean() - mean_out,
            *hu,
        ]
    )


def texture_features(image: np.ndarray) -> np.ndarray:
    q = (image // 8).astype(np.uint8)  # 32 grey levels keep the GLCM well populated
    glcm = graycomatrix(q, [1, 3], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    props = [
        float(graycoprops(glcm, k).mean())
        for k in ("contrast", "homogeneity", "energy", "correlation")
    ]
    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    hist = np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size
    f = image.astype(float)
    return np.array([f.mean(), f.std(), *np.percentile(f, [5, 95]), *props, *hist])


def extract(image: np.ndarray, cfg: ClassicalConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(features, mask)`` for one grayscale ``uint8`` image."""
    mask = segment(image, cfg)
    return np.concatenate([region_features(image, mask), texture_features(image)]), mask


def dice_iou(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """Dice and IoU of two binary masks; both empty counts as a perfect match."""
    p, t = pred > 0, true > 0
    inter = float((p & t).sum())
    total = float(p.sum() + t.sum())
    union = float((p | t).sum())
    if total == 0:
        return 1.0, 1.0
    return 2 * inter / total, inter / union
