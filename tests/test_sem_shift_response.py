"""Shift detection and few-label recalibration on synthetic SEM outputs."""

from __future__ import annotations

import numpy as np

from reliable_adc.sem.shift_response import shift_response
from reliable_adc.uncertainty.calibration import softmax


def logits_for(y: np.ndarray, margin: float, rng: np.random.Generator, flip: float) -> np.ndarray:
    lg = rng.normal(0, 1, (len(y), 4))
    wrong = rng.random(len(y)) < flip
    lg[np.arange(len(y)), y] += np.where(wrong, 0.0, margin)
    lg[np.arange(len(y)), (y + 1) % 4] += np.where(wrong, margin / 3, 0.0)  # errors are less sure
    return lg


def test_shift_is_flagged_and_recalibration_restores_the_target():
    rng = np.random.default_rng(0)
    yv, yt = rng.integers(0, 4, 600), rng.integers(0, 4, 900)
    p_ref = softmax(logits_for(yv, 6.0, rng, 0.01))
    p_clean = softmax(logits_for(yt, 6.0, rng, 0.01))
    # degraded images: smaller margins and many more errors
    shifted = {"blur_s3": logits_for(yt, 3.0, rng, 0.08)}
    res = shift_response(p_ref, p_clean, shifted, yt, 1.0, repeats=10, n_batches=40)
    assert res["shiftdet_clean_b25"] <= 0.15
    assert res["shiftdet_blur_s3_b50"] >= 0.9
    assert res["recal_blur_s3_n200_risk"] <= 0.03
    assert 0 <= res["recal_blur_s3_n200_coverage"] < 1
    assert "recal_blur_s3_n50_lac_coverage" in res
