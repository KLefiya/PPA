"""Synthetic stand-ins for WM-811K so tests never need the real dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reliable_adc.data.wm811k import CLASSES


def _disc(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    inside = ((yy - (h - 1) / 2) / (h / 2)) ** 2 + ((xx - (w - 1) / 2) / (w / 2)) ** 2 <= 1
    return inside.astype(np.uint8)  # 1 = passing die, 0 = no die


def make_fake_lswmd(
    n_lots: int = 8, wafers_per_lot: int = 10, seed: int = 0, duplicates: bool = True
) -> pd.DataFrame:
    """A DataFrame with the same columns and label encoding as LSWMD.pkl.

    Lots alternate between the official train and test split; every third lot is
    unlabelled. With ``duplicates=True`` two extra rows are appended: a test copy of a
    training map with the same label, and a copy with a conflicting label.
    """
    rng = np.random.default_rng(seed)
    shapes = [(26, 26), (30, 34), (45, 48)]
    rows = []
    for lot in range(n_lots):
        split = "Training" if lot % 2 == 0 else "Test"
        labelled = lot % 3 != 2
        h, w = shapes[lot % len(shapes)]
        for k in range(wafers_per_lot):
            wafer = _disc(h, w)
            fail = (rng.random((h, w)) < 0.05) & (wafer == 1)
            wafer[fail] = 2
            label = CLASSES[(lot + k) % len(CLASSES)]
            rows.append(
                {
                    "waferMap": wafer,
                    "dieSize": float(wafer.astype(bool).sum()),
                    "lotName": f"lot{lot + 1}",
                    "waferIndex": float(k + 1),
                    "trianTestLabel": np.array([[split]]) if labelled else np.array([]),
                    "failureType": np.array([[label]]) if labelled else np.array([]),
                }
            )
    if duplicates:
        src = rows[0]
        rows.append({**src, "lotName": "lot999", "trianTestLabel": np.array([["Test"]])})
        rows.append({**rows[1], "lotName": "lot998", "failureType": np.array([["Scratch"]])})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_lswmd() -> pd.DataFrame:
    return make_fake_lswmd()
