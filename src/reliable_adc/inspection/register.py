"""Estimate and undo the transform between a reference and a test image.

Convention: a warp ``W`` is a 2x3 matrix mapping reference coordinates to test
coordinates, the same direction as the matrix :func:`perturb.apply` returns, so
registration error is ``|W p - W_true p|`` averaged over the image.

* ``phase``: phase correlation with sub-pixel upsampling; translation only.
* ``ecc``: OpenCV's enhanced correlation coefficient maximisation for a rigid
  (Euclidean) warp, started from the phase-correlation estimate. ECC is invariant to
  gain and offset, which matters because illumination drifts.
"""

from __future__ import annotations

import contextlib

import cv2
import numpy as np
from skimage.registration import phase_cross_correlation

METHODS = ("none", "phase", "ecc")


def identity() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def estimate_translation(reference: np.ndarray, test: np.ndarray, upsample: int = 20) -> np.ndarray:
    shift, _, _ = phase_cross_correlation(
        reference.astype(np.float32), test.astype(np.float32), upsample_factor=upsample
    )
    # ``shift`` moves ``test`` onto ``reference``; the warp goes the other way.
    dy, dx = float(shift[0]), float(shift[1])
    return np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])


def estimate_rigid_ecc(
    reference: np.ndarray,
    test: np.ndarray,
    init: np.ndarray | None = None,
    iterations: int = 200,
    eps: float = 1e-6,
    smooth: int = 5,
) -> np.ndarray:
    start = (estimate_translation(reference, test) if init is None else init).astype(np.float32)
    warp = start
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    # If ECC does not converge, keep the initial (phase-correlation) estimate.
    with contextlib.suppress(cv2.error):
        _, refined = cv2.findTransformECC(
            reference.astype(np.float32),
            test.astype(np.float32),
            start.copy(),
            cv2.MOTION_EUCLIDEAN,
            criteria,
            np.ones(reference.shape[:2], np.uint8),
            smooth,
        )
        warp = np.asarray(refined, np.float32)
    return warp.astype(np.float64)


def estimate(reference: np.ndarray, test: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return identity()
    if method == "phase":
        return estimate_translation(reference, test)
    if method == "ecc":
        return estimate_rigid_ecc(reference, test)
    raise ValueError(f"unknown registration method {method!r}; choose from {METHODS}")


def align(test: np.ndarray, warp: np.ndarray) -> np.ndarray:
    """Resample ``test`` into reference coordinates."""
    h, w = test.shape[:2]
    return cv2.warpAffine(
        test,
        warp.astype(np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def warp_error(
    estimated: np.ndarray, true: np.ndarray, shape: tuple[int, int], step: int = 32
) -> float:
    """Mean displacement (pixels) between two warps over a grid of image points."""
    h, w = shape
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    return float(np.linalg.norm(estimated @ pts - true @ pts, axis=0).mean())
