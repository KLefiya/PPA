import numpy as np
import pytest

from reliable_adc.metrics import (
    brier,
    classification_report,
    ece,
    lot_bootstrap_ci,
    macro_f1,
    nll,
    per_class_recall,
)


def test_perfect_predictions():
    y = np.array([0, 1, 2, 2])
    proba = np.eye(3)[y]
    assert nll(y, proba) == pytest.approx(0.0, abs=1e-9)
    assert brier(y, proba) == pytest.approx(0.0)
    assert ece(y, proba) == pytest.approx(0.0)
    assert macro_f1(y, y, 3) == pytest.approx(1.0)


def test_known_values():
    y = np.array([0, 1])
    proba = np.array([[0.8, 0.2], [0.6, 0.4]])
    assert nll(y, proba) == pytest.approx(-(np.log(0.8) + np.log(0.4)) / 2)
    assert brier(y, proba) == pytest.approx(((0.2**2 + 0.2**2) + (0.6**2 + 0.6**2)) / 2)
    # both predicted class 0; confidences 0.8 (right) and 0.6 (wrong) in different bins
    assert ece(y, proba, n_bins=10) == pytest.approx(0.5 * 0.2 + 0.5 * 0.6)


def test_ece_of_calibrated_predictor_is_small():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 20000)
    correct = rng.random(20000) < conf
    y = np.where(correct, 0, 1)
    proba = np.column_stack([conf, 1 - conf])
    assert ece(y, proba) < 0.02


def test_recall_is_nan_for_absent_class():
    recall = per_class_recall(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert recall[0] == pytest.approx(0.5)
    assert recall[1] == pytest.approx(1.0)
    assert np.isnan(recall[2])


def test_report_shape_check_and_contents():
    y = np.array([0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])
    report = classification_report(y, proba, ["a", "b"])
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["per_class_recall"] == {"a": 1.0, "b": 0.5}
    assert report["confusion_matrix"] == [[1, 0], [1, 1]]
    with pytest.raises(ValueError, match="shape"):
        classification_report(y, proba, ["a", "b", "c"])


def test_lot_bootstrap_ci_brackets_point_and_widens_with_lot_effects():
    rng = np.random.default_rng(0)
    n_lots, per_lot = 40, 25
    lots = np.repeat(np.arange(n_lots), per_lot)
    lot_acc = rng.uniform(0.5, 1.0, n_lots)
    correct = (rng.random(n_lots * per_lot) < np.repeat(lot_acc, per_lot)).astype(float)
    point, lo, hi = lot_bootstrap_ci(lambda idx: correct[idx].mean(), lots, n_boot=500)
    assert lo < point < hi
    _, lo_w, hi_w = lot_bootstrap_ci(
        lambda idx: correct[idx].mean(), np.arange(len(lots)), n_boot=500
    )
    assert (hi - lo) > (hi_w - lo_w)  # wafer-level bootstrap is overconfident
