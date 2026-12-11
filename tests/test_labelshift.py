import numpy as np
import pytest

from reliable_adc.uncertainty.conformal import (
    calibrate,
    conformal_quantile,
    predict_sets,
    set_metrics,
)
from reliable_adc.uncertainty.labelshift import (
    adjust_proba,
    bbse_prior,
    class_prior,
    em_prior,
    weighted_threshold_for_risk,
    weighted_threshold_per_class,
)
from reliable_adc.uncertainty.selective import evaluate_threshold

K = 4
MEANS = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])


def _draw(prior: np.ndarray, n: int, rng: np.random.Generator, source_prior: np.ndarray):
    """Gaussian classes; returns Bayes posteriors under ``source_prior`` and labels."""
    y = rng.choice(K, size=n, p=prior)
    x = MEANS[y] + rng.normal(0, 1, (n, 2))
    loglik = -0.5 * ((x[:, None, :] - MEANS[None]) ** 2).sum(-1)
    logpost = loglik + np.log(source_prior)[None]
    logpost -= logpost.max(1, keepdims=True)
    p = np.exp(logpost)
    return p / p.sum(1, keepdims=True), y


SOURCE = np.array([0.4, 0.3, 0.2, 0.1])
TARGET = np.array([0.85, 0.05, 0.05, 0.05])


def test_class_prior_and_identity_adjustment():
    np.testing.assert_allclose(class_prior(np.array([0, 0, 1]), 3, smoothing=0), [2 / 3, 1 / 3, 0])
    assert class_prior(np.array([0, 0, 1]), 3).min() > 0
    p = np.array([[0.2, 0.8], [0.5, 0.5]])
    np.testing.assert_allclose(adjust_proba(p, np.ones(2)), p)
    np.testing.assert_allclose(
        adjust_proba(p, np.array([3.0, 1.0])), [[0.6 / 1.4, 0.8 / 1.4], [0.75, 0.25]]
    )


@pytest.mark.parametrize("target", [SOURCE, TARGET])
def test_em_and_bbse_recover_target_prior(target):
    rng = np.random.default_rng(0)
    p_src, y_src = _draw(SOURCE, 20000, rng, SOURCE)
    p_tgt, _ = _draw(target, 20000, rng, SOURCE)
    em = em_prior(p_tgt, SOURCE)
    bbse = bbse_prior(p_src, y_src, p_tgt, SOURCE)
    assert np.abs(em - target).sum() < 0.04
    assert np.abs(bbse - target).sum() < 0.06
    np.testing.assert_allclose([em.sum(), bbse.sum()], 1.0)


def test_prior_adjustment_improves_target_accuracy():
    rng = np.random.default_rng(1)
    p_tgt, y_tgt = _draw(TARGET, 20000, rng, SOURCE)
    w = em_prior(p_tgt, SOURCE) / SOURCE
    before = (p_tgt.argmax(1) == y_tgt).mean()
    after = (adjust_proba(p_tgt, w).argmax(1) == y_tgt).mean()
    assert after > before + 0.02


def test_weighted_thresholds_with_unit_weights_match_split_conformal():
    rng = np.random.default_rng(2)
    p, y = _draw(SOURCE, 999, rng, SOURCE)
    q = weighted_threshold_per_class(p, y, np.ones(K), 0.1)
    np.testing.assert_allclose(q, conformal_quantile(1 - p[np.arange(999), y], 0.1))


def test_label_shift_conformal_restores_coverage():
    rng = np.random.default_rng(3)
    covers_plain, covers_weighted = [], []
    for _ in range(10):
        p_cal, y_cal = _draw(SOURCE, 3000, rng, SOURCE)
        p_tgt, y_tgt = _draw(TARGET, 3000, rng, SOURCE)
        w = TARGET / SOURCE
        plain = predict_sets(p_tgt, calibrate(p_cal, y_cal, 0.1))
        weighted = predict_sets(p_tgt, weighted_threshold_per_class(p_cal, y_cal, w, 0.1))
        covers_plain.append(set_metrics(plain, y_tgt)["coverage"])
        covers_weighted.append(set_metrics(weighted, y_tgt)["coverage"])
    # the target is mostly the easiest-to-confuse class 0 region; plain sets drift
    assert abs(np.mean(covers_weighted) - 0.9) < 0.02
    assert abs(np.mean(covers_weighted) - 0.9) < abs(np.mean(covers_plain) - 0.9)


def test_weighted_risk_threshold_targets_the_shifted_mix():
    rng = np.random.default_rng(4)
    p_cal, y_cal = _draw(SOURCE, 20000, rng, SOURCE)
    p_tgt, y_tgt = _draw(TARGET, 20000, rng, SOURCE)
    w = TARGET / SOURCE
    conf, correct = p_cal.max(1), p_cal.argmax(1) == y_cal
    t = weighted_threshold_for_risk(conf, correct, w[y_cal], 0.05)
    res = evaluate_threshold(p_tgt.max(1), p_tgt.argmax(1) == y_tgt, t)
    assert abs(res["risk"] - 0.05) < 0.01
    assert weighted_threshold_for_risk(conf, np.zeros_like(correct), w[y_cal], 0.05) == np.inf
