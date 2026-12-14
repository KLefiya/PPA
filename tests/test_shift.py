import numpy as np
import pytest

from reliable_adc.uncertainty.calibration import softmax
from reliable_adc.uncertainty.selective import evaluate_threshold, threshold_for_risk
from reliable_adc.uncertainty.shift import bbsd_pvalue, detection_rate, few_label_recalibration


def _data(n: int, rng: np.random.Generator, shift: float = 0.0):
    """3-class Gaussian-logit data; ``shift`` blurs class 0 (a conditional shift)."""
    y = rng.choice(3, size=n, p=[0.7, 0.2, 0.1])
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), y] += 4.0
    blur = (y == 0) & (rng.random(n) < shift)
    logits[blur, 0] -= 4.0  # these class-0 wafers now look ambiguous
    return softmax(logits), y


def test_bbsd_false_alarm_and_power():
    rng = np.random.default_rng(0)
    ref, _ = _data(4000, rng)
    same, _ = _data(4000, rng)
    shifted, _ = _data(4000, rng, shift=0.4)
    assert bbsd_pvalue(ref, same) > 0.01
    assert bbsd_pvalue(ref, shifted) < 1e-6
    assert detection_rate(ref, same, 200, n_batches=60) <= 0.1
    assert detection_rate(ref, shifted, 200, n_batches=60) >= 0.9
    # bigger batches find a smaller shift more often
    mild, _ = _data(8000, rng, shift=0.05)
    assert detection_rate(ref, mild, 1000, n_batches=40) > detection_rate(
        ref, mild, 50, n_batches=40
    )
    assert np.isnan(detection_rate(ref, same, 10_000))


def test_few_labels_restore_the_risk_target_that_source_calibration_breaks():
    rng = np.random.default_rng(1)
    p_src, y_src = _data(5000, rng)
    p_new, y_new = _data(30000, rng, shift=0.3)
    conf_s, corr_s = p_src.max(1), p_src.argmax(1) == y_src
    # calibrated on the source, the 2% target breaks on the shifted data
    thr = threshold_for_risk(conf_s, corr_s, 0.02)
    broken = evaluate_threshold(p_new.max(1), p_new.argmax(1) == y_new, thr)
    assert broken["risk"] > 0.04

    small = few_label_recalibration(
        p_new, y_new, 300, target_risk=0.02, alphas=(0.1,), route_alpha=0.1, repeats=20
    )
    big = few_label_recalibration(
        p_new, y_new, 3000, target_risk=0.02, alphas=(0.1,), route_alpha=0.1, repeats=20
    )
    # with labels from the new data the target holds again; the bound rarely breaks it
    assert big["emp_risk_mean"] < 0.025
    assert big["bound_violation_rate"] <= 0.15
    assert abs(big["lac_a10_cov_mean"] - 0.9) < 0.02
    # more labels buy more automation at the same guarantee
    assert big["bound_cov_mean"] > small["bound_cov_mean"]
    assert {"auto_share_mean", "auto_purity_p90", "emp_violation_rate"} <= big.keys()


def test_lot_sampling_labels_whole_lots_and_evaluates_on_the_others():
    rng = np.random.default_rng(2)
    p, y = _data(6000, rng, shift=0.2)
    lots = np.repeat(np.arange(240), 25)  # 240 lots of 25 wafers
    out = few_label_recalibration(
        p, y, 1000, target_risk=0.02, alphas=(0.1,), route_alpha=0.1, repeats=10, groups=lots
    )
    assert out["sampling"] == "lot"
    # whole lots: at least the requested labels, less than one extra lot
    assert 1000 <= out["labelled_mean"] < 1025
    assert abs(out["lac_a10_cov_mean"] - 0.9) < 0.03
    # wafer-level bounds are not reported: wafers in a lot are not independent
    assert "emp_violation_rate" in out
    assert not any(key.startswith("bound") for key in out)
    with pytest.raises(ValueError, match="groups"):
        few_label_recalibration(
            p, y, 100, target_risk=0.02, alphas=(0.1,), route_alpha=0.1, groups=lots[:10]
        )


def test_lot_sampling_misses_bad_lots_that_a_wafer_level_bound_would_certify():
    """Codex's counterexample on PR 17: whole-lot errors break wafer-level bounds."""
    rng = np.random.default_rng(4)
    lots = np.repeat(np.arange(240), 25)
    correct = ~np.isin(lots, np.arange(7))  # 7 lots wholly misclassified: 2.9% risk
    conf = np.full(len(lots), 0.9)
    misses = 0
    for _ in range(200):
        lab = np.isin(lots, rng.permutation(240)[:40])
        thr = threshold_for_risk(conf[lab], correct[lab], 0.01, delta=0.05, start_fraction=0.5)
        held_out = evaluate_threshold(conf[~lab], correct[~lab], thr)
        misses += held_out["n_accepted"] > 0 and held_out["risk"] > 0.01
    # far above delta = 5%, which is why few_label_recalibration skips the bound
    assert misses / 200 > 0.15


def test_an_earlier_bound_start_needs_fewer_labels():
    rng = np.random.default_rng(3)
    conf = rng.random(800)
    correct = rng.random(800) > 0.002 * (1 - conf)  # almost no errors
    # a quarter of 1% needs ~1,200 accepted wafers: 800 labels cannot pass
    assert threshold_for_risk(conf, correct, 0.01, delta=0.05) == float("inf")
    # half of 1% starts at ~600
    assert np.isfinite(threshold_for_risk(conf, correct, 0.01, delta=0.05, start_fraction=0.5))
    with pytest.raises(ValueError, match="start_fraction"):
        threshold_for_risk(conf, correct, 0.01, delta=0.05, start_fraction=0)


def test_exact_one_percent_and_empty_acceptance():
    p = np.tile([0.99, 0.01], (200, 1))
    y = np.zeros(200, dtype=int)
    y[np.random.default_rng(0).permutation(200)[[0, 100]]] = 1
    res = few_label_recalibration(
        p, y, 100, target_risk=0.01, alphas=(0.1,), route_alpha=0.1, repeats=1, seed=0
    )
    assert res["emp_errors_total"] == 1
    assert res["emp_accepted_total"] == 100
    assert res["emp_pooled_risk"] == res["emp_risk_mean"] == 0.01
    assert res["emp_violation_rate"] == 0
    assert res["bound_reject_all_rate"] == 1
    assert res["bound_nonempty"] == 0
    for suffix in ("risk_mean", "risk_p90", "violation_rate", "pooled_risk"):
        assert np.isnan(res[f"bound_{suffix}"])
