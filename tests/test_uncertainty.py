import numpy as np
import pytest

from reliable_adc.uncertainty.calibration import fit_temperature, softmax
from reliable_adc.uncertainty.conformal import (
    calibrate,
    conformal_quantile,
    predict_sets,
    score_matrix,
    set_metrics,
)
from reliable_adc.uncertainty.selective import (
    aurc,
    evaluate_threshold,
    risk_coverage,
    threshold_for_risk,
)


def _sample(n: int, k: int, scale: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Logits and labels drawn from softmax(logits): perfectly calibrated at T=1."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, scale, size=(n, k))
    p = softmax(logits)
    y = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
    return logits, y


def test_softmax_rows_sum_to_one_and_reject_bad_temperature():
    p = softmax(np.array([[1000.0, 0.0], [0.0, 0.0]]))
    np.testing.assert_allclose(p.sum(1), 1.0)
    np.testing.assert_allclose(p[1], [0.5, 0.5])
    with pytest.raises(ValueError):
        softmax(np.zeros((1, 2)), temperature=0)


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_fit_temperature_recovers_miscalibration(scale):
    logits, y = _sample(20000, 5, 2.0, seed=1)
    # the model reports logits scaled by `scale` (> 1: overconfident); T = scale undoes it
    t = fit_temperature(logits * scale, y)
    assert t == pytest.approx(scale, rel=0.08)


def test_temperature_keeps_argmax():
    logits, y = _sample(500, 4, 2.0, seed=2)
    t = fit_temperature(logits * 3, y)
    np.testing.assert_array_equal(softmax(logits * 3, t).argmax(1), logits.argmax(1))


def test_risk_coverage_groups_ties():
    conf = np.array([0.9, 0.9, 0.8, 0.5])
    correct = np.array([1, 0, 1, 0])
    cov, risk = risk_coverage(conf, correct)
    np.testing.assert_allclose(cov, [0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0.5, 1 / 3, 0.5])


def test_aurc_without_ties_is_mean_selective_risk():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 0, 1, 1])
    expected = np.mean([0 / 1, 1 / 2, 1 / 3, 1 / 4])
    assert aurc(conf, correct) == pytest.approx(expected)
    # a perfect ranking (all errors last) beats the reverse
    good = aurc(np.array([4, 3, 2, 1.0]), np.array([1, 1, 0, 0]))
    bad = aurc(np.array([4, 3, 2, 1.0]), np.array([0, 0, 1, 1]))
    assert good < bad


def test_threshold_for_risk_meets_target_on_calibration_data():
    rng = np.random.default_rng(0)
    conf = rng.random(5000)
    correct = rng.random(5000) < conf  # higher confidence, fewer errors
    for target in (0.05, 0.1, 0.2):
        t = threshold_for_risk(conf, correct, target)
        res = evaluate_threshold(conf, correct, t)
        assert res["risk"] <= target + 1e-12
        # one step lower would break the target or there is no lower step
        lower = conf[conf < t]
        if len(lower):
            assert evaluate_threshold(conf, correct, lower.max())["risk"] > target


def test_threshold_with_bound_is_more_conservative_and_inf_when_impossible():
    rng = np.random.default_rng(1)
    conf = rng.random(2000)
    correct = rng.random(2000) < conf
    t_emp = threshold_for_risk(conf, correct, 0.1)
    t_ub = threshold_for_risk(conf, correct, 0.1, delta=0.05)
    assert t_ub >= t_emp
    assert threshold_for_risk(conf, np.zeros(2000, bool), 0.1) == float("inf")
    # zero target: the bounded rule can never certify it; the empirical one can
    assert threshold_for_risk(conf, np.ones(2000, bool), 0.0, delta=0.05) == float("inf")
    assert threshold_for_risk(conf, np.ones(2000, bool), 0.0) == conf.min()
    res = evaluate_threshold(conf, correct, float("inf"))
    assert res["n_accepted"] == 0 and np.isnan(res["risk"])


def test_bounded_threshold_controls_risk_after_search():
    # Confidence carries no information and every threshold has true risk 0.101,
    # just above the 0.1 target: a valid procedure may pick a threshold in at
    # most about delta of the draws (pointwise bounds picked one ~25% of the time).
    rng = np.random.default_rng(7)
    draws, picked = 400, 0
    for _ in range(draws):
        conf = rng.random(1000)
        correct = rng.random(1000) >= 0.101
        picked += threshold_for_risk(conf, correct, 0.1, delta=0.05) < float("inf")
    assert picked / draws <= 0.05 + 0.03


def test_bounded_threshold_finds_safe_region():
    # the top half is almost always right, the bottom half is a coin flip
    rng = np.random.default_rng(8)
    conf = rng.random(4000)
    correct = np.where(conf > 0.5, rng.random(4000) > 0.01, rng.random(4000) > 0.5)
    t = threshold_for_risk(conf, correct, 0.05, delta=0.05)
    assert 0.4 < t < 0.6


def test_conformal_quantile_finite_sample_rank():
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10 * 0.9) = 9th smallest
    assert conformal_quantile(scores, 0.5) == 5.0  # ceil(10 * 0.5) = 5th smallest
    assert conformal_quantile(scores[:3], 0.1) == float("inf")  # ceil(4 * 0.9) = 4 > 3
    assert conformal_quantile(np.array([]), 0.1) == float("inf")


def test_bound_uses_external_pilot_grid():
    scores = np.linspace(0.75, 1, 1500)
    thr = threshold_for_risk(
        scores, np.ones(1500, bool), 0.01, delta=0.05, pilot_conf=np.array([0.73, 0.8])
    )
    assert thr == 0.73
    assert not np.any(scores == thr)


def test_aps_scores_are_cumulative_mass_in_rank_order():
    p = np.array([[0.1, 0.6, 0.3]])
    np.testing.assert_allclose(score_matrix(p, "aps"), [[1.0, 0.6, 0.9]])
    # randomised: mass strictly above the class plus u times its own mass
    np.testing.assert_allclose(score_matrix(p, "aps", np.array([0.5])), [[0.95, 0.3, 0.75]])
    np.testing.assert_allclose(score_matrix(p, "lac"), [[0.9, 0.4, 0.7]])
    with pytest.raises(ValueError):
        score_matrix(p, "raps")  # type: ignore[arg-type]


@pytest.mark.parametrize("score", ["lac", "aps"])
@pytest.mark.parametrize("class_conditional", [False, True])
def test_conformal_coverage_holds_on_exchangeable_data(score, class_conditional):
    alpha = 0.1
    coverages, class_cov = [], np.zeros((20, 5))
    for seed in range(20):
        logits, y = _sample(4000, 5, 1.5, seed=100 + seed)
        p = softmax(logits)
        q = calibrate(p[:2000], y[:2000], alpha, score=score, class_conditional=class_conditional)
        m = set_metrics(predict_sets(p[2000:], q, score=score), y[2000:])
        coverages.append(m["coverage"])
        class_cov[seed] = [m["per_class_coverage"][c] for c in range(5)]
    # the guarantee is on average over calibration draws
    assert np.mean(coverages) >= 1 - alpha - 0.01
    if class_conditional:
        # every class is covered on average; the min of noisy per-run values is not
        assert class_cov.mean(axis=0).min() >= 1 - alpha - 0.02


def test_class_conditional_fixes_undercovered_class():
    # class 1 is hard (low probability on its true label); a marginal threshold
    # tuned on the easy majority under-covers it, the per-class one does not
    rng = np.random.default_rng(3)
    n = 6000
    y = (rng.random(n) < 0.1).astype(int)
    p1 = np.where(y == 1, rng.uniform(0.2, 0.6, n), rng.uniform(0.0, 0.1, n))
    p = np.stack([1 - p1, p1], axis=1)
    cal, test = slice(0, 3000), slice(3000, n)
    marg = set_metrics(predict_sets(p[test], calibrate(p[cal], y[cal], 0.1)), y[test])
    mond = set_metrics(
        predict_sets(p[test], calibrate(p[cal], y[cal], 0.1, class_conditional=True)), y[test]
    )
    assert marg["per_class_coverage"][1] < 0.85
    assert mond["per_class_coverage"][1] >= 0.85


def test_absent_class_is_always_included_and_alpha_checked():
    p = softmax(np.random.default_rng(0).normal(size=(50, 3)))
    y = np.zeros(50, dtype=int)
    q = calibrate(p, y, 0.1, class_conditional=True)
    assert np.isinf(q[1]) and np.isinf(q[2])
    assert predict_sets(p, q)[:, 1:].all()
    with pytest.raises(ValueError):
        calibrate(p, y, 1.5)


def test_set_metrics_counts():
    sets = np.array([[True, False], [True, True], [False, False]])
    m = set_metrics(sets, np.array([0, 1, 1]))
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["mean_size"] == pytest.approx(1.0)
    assert m["size_counts"] == [1, 1, 1]
    assert m["empty_rate"] == pytest.approx(1 / 3)
    assert m["per_class_coverage"] == {0: 1.0, 1: 0.5}


def test_routing_by_set_size():
    from reliable_adc.uncertainty.routing import ASSIST, AUTO, MANUAL, route, routing_metrics

    sets = np.array(
        [
            [1, 0, 0, 0],  # auto, correct
            [0, 1, 0, 0],  # auto, wrong
            [1, 1, 0, 0],  # assist, hit
            [0, 1, 1, 1],  # assist (size 3), miss
            [1, 1, 1, 1],  # manual (too large)
            [0, 0, 0, 0],  # manual (empty)
        ],
        dtype=bool,
    )
    y = np.array([0, 0, 1, 0, 2, 3])
    r = route(sets, max_assist=3)
    np.testing.assert_array_equal(r, [AUTO, AUTO, ASSIST, ASSIST, MANUAL, MANUAL])
    m = routing_metrics(sets, y, r)
    assert m["auto_share"] == pytest.approx(2 / 6)
    assert m["assist_share"] == pytest.approx(2 / 6)
    assert m["manual_share"] == pytest.approx(2 / 6)
    assert m["auto_purity"] == pytest.approx(0.5)
    assert m["assist_hit_rate"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        route(sets, max_assist=1)


def test_randomized_aps_covers_very_confident_class():
    # class 0 is always right with p ~ 1; the rest is a noisy 3-class problem.
    # Deterministic APS gives class 0 a score ~1 and drops it from its own set;
    # randomised APS does not.
    rng = np.random.default_rng(11)
    n = 6000
    confident = rng.random(n) < 0.3
    logits = rng.normal(0, 1, (n, 4))
    logits[:, 0] -= 4
    logits[confident, 0] = 20
    p = softmax(logits)
    y = np.where(
        confident,
        0,
        1 + (p[:, 1:].cumsum(1) / p[:, 1:].sum(1, keepdims=True) > rng.random((n, 1))).argmax(1),
    )
    cal, test = slice(0, 3000), slice(3000, n)
    for randomized, ok in ((False, False), (True, True)):
        q = calibrate(p[cal], y[cal], 0.1, score="aps", randomized=randomized)
        m = set_metrics(predict_sets(p[test], q, score="aps", randomized=randomized), y[test])
        assert (m["per_class_coverage"][0] > 0.85) is ok
        if randomized:
            assert abs(m["coverage"] - 0.9) < 0.03
