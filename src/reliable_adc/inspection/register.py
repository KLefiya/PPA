"""Estimate and undo the transform between a reference and a test image.

Convention: a warp ``W`` is a 2x3 matrix mapping reference coordinates to test
coordinates, the same direction as the matrix :func:`perturb.apply` returns, so
registration error is ``|W p - W_true p|`` averaged over the image.

* ``phase``: phase correlation, translation only. Circuit layouts repeat (parallel
  traces, pad arrays), so the correlation surface has several near-equal peaks one
  pitch apart; an unconstrained argmax can jump a whole pitch. The peak is therefore
  searched only within ``max_shift`` pixels, the stage's known positioning accuracy,
  on Hann-windowed images, and refined to sub-pixel by a parabolic fit.
* ``ecc``: OpenCV's enhanced correlation coefficient maximisation for a rigid
  (Euclidean) warp, started from the phase-correlation estimate. ECC is invariant to
  gain and offset, which matters because illumination drifts. A result that moves
  further than ``max_shift`` from its start is treated as divergence and rejected.
"""

from __future__ import annotations

import contextlib

import cv2
import numpy as np

METHODS = ("none", "phase", "ecc")
MAX_SHIFT = 16.0  # px; above the largest simulated misalignment (10 px + rotation)


def identity() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _local_idft(spectrum: np.ndarray, dy0: float, dx0: float, upsample: int) -> np.ndarray:
    """Inverse DFT of ``spectrum`` on a fine grid of +-0.75 px around ``(dy0, dx0)``.

    The matrix-multiply form of Guizar-Sicairos et al. (2008): only the neighbourhood
    of the peak is evaluated, at ``1/upsample`` px spacing.
    """
    h, w = spectrum.shape
    n = int(np.ceil(1.5 * upsample)) + 1
    grid = (np.arange(n) - n // 2) / upsample
    fy, fx = np.fft.fftfreq(h), np.fft.fftfreq(w)
    ky = np.exp(2j * np.pi * np.outer(dy0 + grid, fy))  # (n, h)
    kx = np.exp(2j * np.pi * np.outer(fx, dx0 + grid))  # (w, n)
    return np.real(ky @ spectrum @ kx)


def estimate_translation(
    reference: np.ndarray, test: np.ndarray, max_shift: float = MAX_SHIFT, upsample: int = 20
) -> np.ndarray:
    """Translation warp from windowed phase correlation, peak searched within ``max_shift``."""
    h, w = reference.shape[:2]
    window = np.outer(np.hanning(h), np.hanning(w))
    ref = (reference.astype(np.float64) - reference.mean()) * window
    tst = (test.astype(np.float64) - test.mean()) * window
    cross = np.fft.fft2(tst) * np.conj(np.fft.fft2(ref))
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.real(np.fft.ifft2(cross))
    # corr[dy, dx] peaks where test(p) ~ reference(p - (dx, dy)); index wraps around.
    r = int(np.floor(max_shift))
    offsets = np.arange(-r, r + 1)
    sub = corr[np.ix_(offsets % h, offsets % w)]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    dy, dx = float(offsets[iy]), float(offsets[ix])
    fine = _local_idft(cross, dy, dx, upsample)
    fy, fx = np.unravel_index(int(np.argmax(fine)), fine.shape)
    n = fine.shape[0]
    dy += (fy - n // 2) / upsample
    dx += (fx - n // 2) / upsample
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


def estimate_rigid_ecc(
    reference: np.ndarray,
    test: np.ndarray,
    init: np.ndarray | None = None,
    iterations: int = 200,
    eps: float = 1e-6,
    smooth: int = 5,
    max_shift: float = MAX_SHIFT,
) -> np.ndarray:
    start = (estimate_translation(reference, test, max_shift) if init is None else init).astype(
        np.float32
    )
    warp = start
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    # If ECC does not converge or runs away, keep the initial (phase-correlation) estimate.
    with contextlib.suppress(cv2.error):
        _, ecc_warp = cv2.findTransformECC(
            reference.astype(np.float32),
            test.astype(np.float32),
            start.copy(),
            cv2.MOTION_EUCLIDEAN,
            criteria,
            np.ones(reference.shape[:2], np.uint8),
            smooth,
        )
        refined = np.asarray(ecc_warp, np.float32)
        h, w = reference.shape[:2]
        if warp_error(refined.astype(np.float64), start.astype(np.float64), (h, w)) <= max_shift:
            warp = refined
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
