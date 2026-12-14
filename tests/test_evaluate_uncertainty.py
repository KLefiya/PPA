import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_run(
    root: Path,
    name: str,
    scheme: str,
    seed: int,
    *,
    done: bool = True,
    ensemble: bool = False,
    data: Path | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    k = 9

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        base = rng.normal(0, 1, (n, k))
        base[np.arange(n), rng.integers(0, k, n)] += rng.uniform(0, 8, n)  # varied confidence
        p = np.exp(base) / np.exp(base).sum(1, keepdims=True)
        y = (p.cumsum(1) > rng.random((n, 1))).argmax(1)  # labels from softmax(base)
        return base * 2.0, y  # reported logits are overconfident by a factor of 2

    val_logits, val_y = draw(4000)
    test_logits, test_y = draw(4000)
    run = root / name
    run.mkdir(parents=True)
    np.savez_compressed(
        run / "logits.npz",
        val_logits=val_logits.astype(np.float32),
        val_y=val_y,
        test_logits=test_logits.astype(np.float32),
        test_y=test_y,
        test_index=np.arange(4000) + 4000,
    )
    cfg = {
        "model": {"arch": "resnet18"},
        "loss": {"name": "ce"},
        "data": {"path": str(data) if data else "data/processed/wm811k_pad64.npz"},
        "split": {"scheme": scheme, "fold": 0},
    }
    if ensemble:
        cfg["ensemble"] = {"members": [f"{name}_s{i}" for i in range(5)]}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    if done:
        (run / "done.json").write_text("{}")


def test_evaluate_uncertainty_end_to_end(tmp_path: Path):
    runs = tmp_path / "runs"
    # processed arrays hold the lot of every wafer: 320 lots of 25
    data = tmp_path / "wm811k_pad64.npz"
    np.savez_compressed(data, lot=np.array([f"lot{i // 25}" for i in range(8000)]))
    _fake_run(runs, "lot_f0_ce_s0", "lot", 0, data=data)
    _fake_run(runs, "lot_f1_ce_s0", "lot", 1, data=data)
    _fake_run(runs, "official_f0_ce_s0", "official", 2, data=data)
    _fake_run(runs, "lot_f2_ce_s0", "lot", 3, done=False)
    _fake_run(runs, "official_f0_ce_ens5", "official", 4, ensemble=True)
    out = tmp_path / "unc"
    _script("evaluate_uncertainty").main(
        [str(runs), "--out", str(out), "--few-label-repeats", "10"]
    )

    assert sorted(p.name for p in out.glob("*.json")) == [
        "lot_f0_ce_s0.json",
        "lot_f1_ce_s0.json",
        "official_f0_ce_ens5.json",
        "official_f0_ce_s0.json",
    ]
    res = json.loads((out / "lot_f0_ce_s0.json").read_text())
    flat = res["flat"]
    assert res["calibration_protocol"] == "legacy_reused_validation"
    assert flat["emp_risk_at_1pct"] == flat["risk_at_1pct"]
    assert "bound_risk_at_1pct" in flat
    assert res["few_label"][0]["bound_risk_mean"] is None
    # T is fitted on one half of validation, thresholds and sets on the other
    assert res["n_temperature_fit"] + res["n_calibration"] == 4000
    assert all(row["val"]["n"] == res["n_calibration"] for row in res["selective"])
    # logits were doubled, so the fitted temperature is about 2 and ECE improves
    assert 1.5 < flat["temperature"] < 2.6
    assert flat["ece_ts"] < flat["ece_raw"]
    # validation and test come from the same distribution here: targets roughly hold
    assert flat["risk_at_5pct"] <= 0.08
    assert abs(flat["lac_marg_a10_cov"] - 0.9) < 0.05
    # no shift between validation and test: the estimated prior barely moves
    ls = res["label_shift"]
    assert set(ls) >= {"em", "bbse", "oracle", "source_prior", "true_prior"}
    assert ls["em"]["prior_l1"] < 0.1 and ls["oracle"]["prior_l1"] < 0.01
    assert abs(ls["oracle"]["lac_a10_cov"] - 0.9) < 0.05
    # no shift: BBSD rarely fires; a few hundred labels give a usable threshold
    assert res["shift_detection"]["rate"]["n500"] <= 0.15
    # 3000 > half of test; random sampling, then whole lots
    assert [(f["sampling"], f["n_labels"]) for f in res["few_label"]] == [
        ("random", 100),
        ("random", 300),
        ("random", 1000),
        ("lot", 100),
        ("lot", 300),
        ("lot", 1000),
    ]
    assert 1000 <= flat["fll1000_labelled_mean"] < 1025
    # without the processed arrays there are no lot ids: random sampling only
    other = json.loads((out / "official_f0_ce_ens5.json").read_text())
    assert {f["sampling"] for f in other["few_label"]} == {"random"}
    assert 0 <= flat["fl1000_bound_cov_mean"] <= 1
    lac_marg = [c for c in res["conformal"] if c["score"] == "lac" and not c["class_conditional"]]
    assert all("routing" in c for c in lac_marg)
    # at alpha = 0.01, below the error rate, short lists appear and go to assist
    assert flat["assist_share"] > 0
    shares = flat["auto_share"] + flat["assist_share"] + flat["manual_share"]
    assert abs(shares - 1.0) < 1e-9
    assert len(res["risk_coverage_test"]["coverage"]) == 100
    assert {(c["score"], c["class_conditional"]) for c in res["conformal"]} == {
        ("lac", False),
        ("lac", True),
        ("aps", False),
        ("aps", True),
    }

    summary = (out / "summary.md").read_text()
    assert "resnet18 / ce / wm811k_pad64" in summary
    assert "Label-shift adaptation: em" in summary
    assert "Shift detection and few-label recalibration" in summary
    assert "Few-label recalibration, whole lots labelled" in summary
    assert "| lot | 2 |" in summary and "| official | 1 |" in summary
    # ensembles get their own section instead of joining the single models
    assert "## resnet18 / ce / wm811k_pad64 / ensemble of 5" in summary


def test_heldout_uses_separate_calibration(tmp_path):
    _fake_run(tmp_path, "new", "lot", 4)
    path = tmp_path / "new" / "logits.npz"
    with np.load(path) as z:
        fields = dict(z)
    for name in ("y", "logits"):
        fields[f"cal_{name}"] = fields[f"val_{name}"][1300:]
        fields[f"val_{name}"] = fields[f"val_{name}"][:1300]
    np.savez(path, **fields)
    driver = _script("evaluate_uncertainty")
    res = driver.evaluate_run(
        path,
        targets=(0.01,),
        alphas=(0.01, 0.1),
        route_alpha=0.01,
        max_assist=3,
        few_label_repeats=1,
    )
    assert res["calibration_protocol"] == "reserved_lots"
    assert res["n_calibration"] == 2700 and res["n_temperature_fit"] == 1300
    assert all(row["val"]["n"] == 2700 for row in res["selective"])
    json.dumps(driver.json_safe(res), allow_nan=False)
