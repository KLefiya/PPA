"""Imaging shifts for robustness tests: what a different tool or recipe changes.

Each corruption is applied to the uint8 test images at three severities,
deterministically from a seed, so every model sees identical inputs.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

SEVERITIES = (1, 2, 3)


def noise(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    return img.astype(float) + rng.normal(0, (6, 12, 24)[s - 1], img.shape)


def contrast(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(float)
    return (f - f.mean()) * (0.75, 0.55, 0.35)[s - 1] + f.mean()


def blur(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), (1.0, 2.0, 3.0)[s - 1]).astype(float)


def charging(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    """A brightness ramp in a random direction, like charging or uneven detection."""
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    a = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(a) * (xx - w / 2) + np.sin(a) * (yy - h / 2)) / (max(h, w) / 2)
    return img.astype(float) + (15, 35, 60)[s - 1] * ramp


CORRUPTIONS: dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "noise": noise,
    "contrast": contrast,
    "blur": blur,
    "charging": charging,
}


def corrupt(images: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")
    fn = CORRUPTIONS[name]
    rng = np.random.default_rng([seed, list(CORRUPTIONS).index(name), severity])
    return np.stack(
        [np.clip(np.rint(fn(im, severity, rng)), 0, 255).astype(np.uint8) for im in images]
    )
