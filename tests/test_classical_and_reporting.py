import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_fake_lswmd
from reliable_adc.baselines.classical import fit_predict
from reliable_adc.data.processed import WaferArrays
from reliable_adc.reporting import aggregate, markdown_table


@pytest.mark.parametrize("model", ["lgbm", "logreg"])
def test_fit_predict_learns_separable_data_and_pads_missing_classes(model):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    x = rng.normal(size=(600, 4)) + np.eye(4)[y] * 4
    tr, va, te = slice(0, 400), slice(400, 500), slice(500, None)
    _, test, _ = fit_predict(model, x[tr], y[tr], x[va], y[va], x[te], 4, n_jobs=1)
    assert test.shape == (100, 4)
    np.testing.assert_allclose(test.sum(axis=1), 1.0, atol=1e-6)
    assert (test[:, 3] == 0).all()  # class 3 never seen in training
    assert (test.argmax(axis=1) == y[500:]).mean() > 0.9


def test_unknown_model():
    x, y = np.zeros((2, 1)), np.zeros(2)
    with pytest.raises(ValueError, match="unknown model"):
        fit_predict("svm", x, y, x, y, x, 2)  # type: ignore[arg-type]


def test_aggregate_and_table():
    records = [
        {"scheme": "random", "metrics": {"macro_f1": 0.9, "ece": 0.01}},
        {"scheme": "random", "metrics": {"macro_f1": 0.8, "ece": 0.03}},
        {"scheme": "official", "metrics": {"macro_f1": 0.5, "ece": 0.1}},
    ]
    summary = aggregate(records, ["macro_f1", "ece"])
    assert summary["random"]["macro_f1"]["mean"] == pytest.approx(0.85)
    assert summary["official"]["macro_f1"]["std"] == 0.0
    table = markdown_table(summary, ["macro_f1", "ece"])
    lines = table.splitlines()
    assert lines[2].startswith("| random | 2 | 0.8500 ± ")
    assert lines[3] == "| official | 1 | 0.5000 | 0.1000 |"


def _script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_classical_end_to_end(tmp_path: Path):
    raw = tmp_path / "LSWMD.pkl"
    make_fake_lswmd(n_lots=30).to_pickle(raw)
    _script("prepare_wm811k").main(
        ["--raw", str(raw), "--out", str(tmp_path), "--size", "32", "--strategies", "pad"]
    )
    data = tmp_path / "wm811k_pad32.npz"
    _script("make_splits").main(
        [
            "--data",
            str(data),
            "--out",
            str(tmp_path / "splits"),
            "--folds",
            "3",
            "--val-frac",
            "0.25",
        ]
    )
    out = tmp_path / "run"
    _script("run_classical").main(
        [
            "--data",
            str(data),
            "--splits",
            str(tmp_path / "splits"),
            "--out",
            str(out),
            "--schemes",
            "random",
            "official",
            "--n-jobs",
            "1",
            "--n-boot",
            "20",
        ]
    )
    results = json.loads((out / "results.json").read_text())
    assert {r["scheme"] for r in results["folds"]} == {"random", "official"}
    assert len(results["folds"]) == 4
    assert (out / "preds" / "official_fold0.npz").exists()
    assert "| random | 3 |" in (out / "summary.md").read_text()
    # features are cached next to the data and reused
    assert data.with_name("wm811k_pad32.features_radon.npz").exists()


def test_lgbm_tolerates_validation_class_missing_from_training():
    rng = np.random.default_rng(1)
    y_train = rng.integers(0, 3, 300)
    x_train = rng.normal(size=(300, 4)) + np.eye(4)[y_train] * 4
    y_val = np.array([0, 1, 2, 3, 3])  # class 3 only in validation
    x_val = rng.normal(size=(5, 4)) + np.eye(4)[y_val] * 4
    _, test, info = fit_predict("lgbm", x_train, y_train, x_val, y_val, x_val, 4, n_jobs=1)
    assert test.shape == (5, 4)
    assert info["val_rows_dropped_for_early_stopping"] == 2


def test_feature_cache_follows_group_order_and_data(tmp_path: Path):
    raw = tmp_path / "LSWMD.pkl"
    make_fake_lswmd(n_lots=12).to_pickle(raw)
    _script("prepare_wm811k").main(
        ["--raw", str(raw), "--out", str(tmp_path), "--size", "16", "--strategies", "pad"]
    )
    data = tmp_path / "wm811k_pad16.npz"
    run = _script("run_classical")
    arrays = WaferArrays.load(data)
    x1, names1 = run.load_or_extract(arrays, data, ["geometry", "density"], 1)
    assert names1[0].startswith("geom_") and names1[-1].startswith("density_")
    assert x1.shape[1] == len(names1)
    # same path, different rows (e.g. rebuilt with another dedup policy) -> recomputed
    smaller = arrays.subset(np.arange(len(arrays) - 3))
    x2, _ = run.load_or_extract(smaller, data, ["geometry", "density"], 1)
    assert len(x2) == len(smaller)
