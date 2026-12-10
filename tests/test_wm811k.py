import copyreg
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reliable_adc.data.wm811k import (
    CLASSES,
    EXPECTED_COUNTS,
    UNLABELLED,
    _LegacyUnpickler,
    _unwrap,
    check_against_published,
    from_dataframe,
    load_canonical,
    read_lswmd,
    save_canonical,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.array([["Center"]]), "Center"),
        (np.array([["Training"]], dtype="<U8"), "Training"),
        (np.array([]), ""),
        ("Scratch", "Scratch"),
        (np.array([["none "]]), "none"),
    ],
)
def test_unwrap(value, expected):
    assert _unwrap(value) == expected


def test_from_dataframe_decodes_labels_and_splits(fake_lswmd: pd.DataFrame):
    table = from_dataframe(fake_lswmd)
    assert len(table) == len(fake_lswmd)
    assert table.maps[0].dtype == np.uint8
    unlabelled = fake_lswmd["failureType"].map(lambda v: np.asarray(v).size == 0).to_numpy()
    assert (table.label[unlabelled] == UNLABELLED).all()
    assert (table.official_split[unlabelled] == "").all()
    assert set(table.official_split[~unlabelled]) == {"train", "test"}
    assert table.label[0] == CLASSES.index("Center")


def test_unknown_class_rejected(fake_lswmd: pd.DataFrame):
    fake_lswmd.at[0, "failureType"] = np.array([["Ring"]])
    with pytest.raises(ValueError, match="unknown failure types"):
        from_dataframe(fake_lswmd)


def test_bad_map_values_rejected(fake_lswmd: pd.DataFrame):
    bad = fake_lswmd.at[0, "waferMap"].copy()
    bad[0, 0] = 3
    fake_lswmd.at[0, "waferMap"] = bad
    with pytest.raises(ValueError, match="values"):
        from_dataframe(fake_lswmd)


def test_missing_column_rejected(fake_lswmd: pd.DataFrame):
    with pytest.raises(KeyError, match="trianTestLabel"):
        from_dataframe(fake_lswmd.drop(columns=["trianTestLabel"]))


def test_canonical_roundtrip(fake_lswmd: pd.DataFrame, tmp_path: Path):
    table = from_dataframe(fake_lswmd)
    save_canonical(table, tmp_path / "c.npz")
    again = load_canonical(tmp_path / "c.npz")
    assert len(again) == len(table)
    for a, b in zip(table.maps, again.maps, strict=True):
        np.testing.assert_array_equal(a, b)
    for name in ("lot", "wafer_index", "die_size", "official_split", "label"):
        np.testing.assert_array_equal(getattr(table, name), getattr(again, name))


def test_read_lswmd_reads_modern_pickle(fake_lswmd: pd.DataFrame, tmp_path: Path):
    fake_lswmd.to_pickle(tmp_path / "LSWMD.pkl")
    df = read_lswmd(tmp_path / "LSWMD.pkl")
    assert list(df.columns) == list(fake_lswmd.columns)


def test_published_check_flags_mismatches(fake_lswmd: pd.DataFrame):
    problems = check_against_published(from_dataframe(fake_lswmd).summary())
    assert any(p.startswith("total") for p in problems)
    exact = {**EXPECTED_COUNTS, "lots": 1}
    assert check_against_published(exact) == []


@pytest.mark.parametrize("bad_value", [1.5, 256, -1])
def test_invalid_values_rejected_before_uint8_cast(fake_lswmd: pd.DataFrame, bad_value):
    bad = fake_lswmd.at[0, "waferMap"].astype(np.float64 if bad_value == 1.5 else np.int64)
    bad[0, 0] = bad_value
    fake_lswmd.at[0, "waferMap"] = bad
    with pytest.raises(ValueError, match="values"):
        from_dataframe(fake_lswmd)


def test_legacy_unpickler_maps_python2_and_old_pandas_modules():
    u = _LegacyUnpickler(io.BytesIO(b""), encoding="latin1", fix_imports=True)
    assert u.find_class("__builtin__", "object") is object
    assert u.find_class("copy_reg", "_reconstructor") is copyreg._reconstructor
    assert u.find_class("pandas.indexes.numeric", "Int64Index") is pd.Index
    assert callable(u.find_class("pandas.indexes.base", "_new_Index"))


def test_legacy_unpickler_loads_python2_style_pickle(fake_lswmd: pd.DataFrame):
    """Protocol-2 pickles name Python 2 modules (``__builtin__``, ``copy_reg``), as
    LSWMD.pkl does; the legacy unpickler must translate them."""
    payload = pickle.dumps(fake_lswmd, protocol=2, fix_imports=True)
    assert b"__builtin__" in payload or b"copy_reg" in payload
    df = _LegacyUnpickler(io.BytesIO(payload), encoding="latin1", fix_imports=True).load()
    assert len(df) == len(fake_lswmd)
