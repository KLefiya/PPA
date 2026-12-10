import json
from pathlib import Path

import numpy as np
import pandas as pd

from reliable_adc.data.dedup import find_duplicates, map_digest
from reliable_adc.data.processed import WaferArrays, build_arrays
from reliable_adc.data.wm811k import from_dataframe


def test_digest_depends_on_shape():
    a = np.zeros((2, 3), np.uint8)
    assert map_digest(a) != map_digest(a.reshape(3, 2))
    assert map_digest(a) == map_digest(a.copy())


def test_policy_drops_conflicts_and_test_copies():
    m1, m2, m3 = (np.full((2, 2), v, np.uint8) for v in (0, 1, 2))
    maps = [m1, m1, m2, m2, m3, m3]
    labels = np.array([0, 0, 1, 2, 3, 3])
    splits = np.array(["train", "test", "train", "train", "test", "test"])
    report = find_duplicates(maps, labels, splits)
    assert report.n_groups == 3
    assert report.cross_split_groups == [[0, 1]]
    assert report.conflicting_groups == [[2, 3]]
    assert report.drop == [1, 2, 3]  # same-split duplicate (4, 5) is kept
    np.testing.assert_array_equal(report.keep_mask(), [True, False, False, False, True, True])
    json.dumps(report.to_dict())


def test_build_arrays_on_fake_data(fake_lswmd: pd.DataFrame, tmp_path: Path):
    table = from_dataframe(fake_lswmd)
    arrays, report = build_arrays(table, 32, "pad")
    assert report is not None
    assert len(report.cross_split_groups) == 1
    assert len(report.conflicting_groups) == 1
    assert len(arrays) == int(table.labelled.sum()) - len(report.drop)
    assert arrays.x.shape[1:] == (32, 32)
    assert (arrays.y >= 0).all()
    # metadata stays row-aligned with the source table
    i = 5
    src = arrays.source_index[i]
    assert arrays.lot[i] == table.lot[src]
    assert arrays.fail_count[i] == int((table.maps[src] == 2).sum())

    arrays.save(tmp_path / "a.npz", strategy="pad", size=32)
    again = WaferArrays.load(tmp_path / "a.npz")
    np.testing.assert_array_equal(again.x, arrays.x)
    np.testing.assert_array_equal(again.lot, arrays.lot)
    np.testing.assert_array_equal(arrays.subset(np.array([0, 2])).y, arrays.y[[0, 2]])


def test_build_arrays_without_dedup(fake_lswmd: pd.DataFrame):
    table = from_dataframe(fake_lswmd)
    arrays, report = build_arrays(table, 16, "stretch", dedup=False)
    assert report is None
    assert len(arrays) == int(table.labelled.sum())
