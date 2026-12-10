import importlib.util
import json
from pathlib import Path

import pandas as pd

from reliable_adc.data.processed import WaferArrays

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_wm811k.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("prepare_wm811k", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_end_to_end(fake_lswmd: pd.DataFrame, tmp_path: Path):
    raw = tmp_path / "LSWMD.pkl"
    fake_lswmd.to_pickle(raw)
    out = tmp_path / "processed"
    script = _load_script()
    script.main(["--raw", str(raw), "--out", str(out), "--size", "32"])

    report = json.loads((out / "data_report.json").read_text())
    assert report["published_count_mismatches"]  # fake data never matches
    assert report["dedup"]["rows_dropped"] == 3
    assert report["lots"]["lots_in_both_official_splits"] == 0
    for strategy in ("stretch", "pad"):
        arrays = WaferArrays.load(out / f"wm811k_{strategy}32.npz")
        assert arrays.x.shape[1:] == (32, 32)

    # second run uses the canonical cache and needs no --raw
    raw.unlink()
    script.main(["--out", str(out), "--size", "16", "--strategies", "pad"])
    assert (out / "wm811k_pad16.npz").exists()
