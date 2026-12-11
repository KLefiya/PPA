"""Simulate what a real tool adds to a perfectly aligned pair.

DeepPCB pairs are already registered and binarised, so registration would be
trivial. A stage never repeats a position exactly and illumination drifts, so the
test image is moved by a sub-pixel rigid transform and given a gain, offset, blur and
noise. The transform is returned so registration error can be measured exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

LEVELS = ("none", "mild", "strong")

# (max shift px, max rotation deg, gain range, max offset, noise sigma, blur sigma)
_LEVEL_PARAMS = {
    "none": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "mild": (3.0, 0.5, 0.10, 10.0, 3.0, 0.5),
    "strong": (10.0, 2.0, 0.25, 25.0, 8.0, 1.0),
}


@dataclass(frozen=True)
class Misalignment:
    dx: float = 0.0
    dy: float = 0.0
    angle_deg: float = 0.0
    gain: float = 1.0
    offset: float = 0.0
    noise_sigma: float = 0.0
    blur_sigma: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def sample_misalignment(rng: np.random.Generator, level: str) -> Misalignment:
    if level not in _LEVEL_PARAMS:
        raise ValueError(f"unknown level {level!r}; choose from {LEVELS}")
    shift, angle, gain, offset, noise, blur = _LEVEL_PARAMS[level]
    return Misalignment(
        dx=float(rng.uniform(-shift, shift)),
        dy=float(rng.uniform(-shift, shift)),
        angle_deg=float(rng.uniform(-angle, angle)),
        gain=float(rng.uniform(1 - gain, 1 + gain)),
        offset=float(rng.uniform(-offset, offset)),
        noise_sigma=noise,
        blur_sigma=blur,
    )


def rigid_matrix(shape: tuple[int, int], dx: float, dy: float, angle_deg: float) -> np.ndarray:
    """2x3 matrix rotating about the image centre, then translating by ``(dx, dy)``."""
    h, w = shape
    m = np.asarray(cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle_deg, 1.0), float)
    m[:, 2] += np.array([dx, dy])
    return m


def apply(
    image: np.ndarray, mis: Misalignment, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the perturbed image and the 2x3 matrix mapping input to output coordinates."""
    m = rigid_matrix(image.shape[:2], mis.dx, mis.dy, mis.angle_deg)
    out = cv2.warpAffine(
        image.astype(np.float32),
        m,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if mis.blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), mis.blur_sigma)
    out = out * mis.gain + mis.offset
    if mis.noise_sigma > 0:
        out = out + rng.normal(0.0, mis.noise_sigma, out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), m
