"""Detect an imaging shift and recover from it with a few reviewed images (SEM).

Under heavy blur, noise or charging, thresholds chosen on clean validation data no
longer hold: the 1% target realised 2.9-5% for single models in the first A+ run.
This applies the two responses that M2 tested on wafer maps:

- **Detect** from outputs alone, before any label: black-box shift detection
  (BBSD, a KS test per softmax dimension with a Bonferroni correction) between
  clean validation probabilities and a batch of new images. Reported as the share
  of random batches flagged, per batch size; on clean test images it is the false
  alarm rate.
- **Recalibrate** on ``n`` reviewed images of the shifted data: refit the risk
  threshold and the conformal quantile on them, evaluate on the rest.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reliable_adc.uncertainty.calibration import softmax
from reliable_adc.uncertainty.shift import detection_rate, few_label_recalibration

BATCHES = (10, 25, 50)
LABELS = (50, 100, 200)


def shift_response(
    p_ref: np.ndarray,
    p_clean: np.ndarray,
    shifted_logits: dict[str, np.ndarray],
    y_test: np.ndarray,
    temperature: float,
    *,
    target: float = 0.01,
    batches: Sequence[int] = BATCHES,
    labels: Sequence[int] = LABELS,
    repeats: int = 20,
    n_batches: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Flat metrics: ``shiftdet_<name>_b<size>`` and ``recal_<name>_n<labels>_*``.

    ``p_ref`` are clean validation probabilities (the reference for BBSD),
    ``p_clean`` the clean test probabilities (false alarms), both after the same
    temperature that is applied to ``shifted_logits``.
    """
    out: dict[str, float] = {}
    for b in batches:
        out[f"shiftdet_clean_b{b}"] = detection_rate(
            p_ref, p_clean, b, n_batches=n_batches, seed=seed
        )
    for name, lg in shifted_logits.items():
        p = softmax(lg, temperature)
        for b in batches:
            out[f"shiftdet_{name}_b{b}"] = detection_rate(
                p_ref, p, b, n_batches=n_batches, seed=seed
            )
        for n in labels:
            if n >= len(y_test):
                continue
            r = few_label_recalibration(
                p,
                y_test,
                n,
                target_risk=target,
                alphas=(0.1,),
                route_alpha=0.1,
                repeats=repeats,
                seed=seed,
            )
            out[f"recal_{name}_n{n}_risk"] = r["emp_risk_mean"]
            out[f"recal_{name}_n{n}_risk_p90"] = r["emp_risk_p90"]
            out[f"recal_{name}_n{n}_coverage"] = r["emp_cov_mean"]
            out[f"recal_{name}_n{n}_lac_coverage"] = r["lac_a10_cov_mean"]
    return out
