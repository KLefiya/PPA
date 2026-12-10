"""Load WM-811K (``LSWMD.pkl``) into a version-independent canonical form.

``LSWMD.pkl`` is a pandas DataFrame pickled with a 2017-era pandas. Its quirks:

* columns ``waferMap``, ``dieSize``, ``lotName``, ``waferIndex``,
  ``trianTestLabel`` (sic) and ``failureType``;
* labels are nested NumPy arrays such as ``array([['Center']])``, and an empty
  array means "unlabelled";
* each wafer map is a 2-D array with 0 = no die, 1 = passing die, 2 = failing die,
  and map sizes vary with the product's die layout.

Because unpickling depends on the installed pandas, the loader converts the pickle
once into :class:`WaferTable` and stores it as a plain ``.npz`` file
(:func:`save_canonical`). Everything downstream reads that file, never the pickle.
"""

from __future__ import annotations

import importlib
import pickle
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Class names in a fixed order; the integer label of a class is its position here.
CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
)
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
UNLABELLED = -1

#: Published per-class counts of labelled wafers (Wu et al., 2015).
EXPECTED_CLASS_COUNTS: dict[str, int] = {
    "Center": 4_294,
    "Donut": 555,
    "Edge-Loc": 5_189,
    "Edge-Ring": 9_680,
    "Loc": 3_593,
    "Near-full": 149,
    "Random": 866,
    "Scratch": 1_193,
    "none": 147_431,
}
#: Published dataset-level counts, used as a sanity check after loading.
EXPECTED_COUNTS: dict[str, Any] = {
    "total": 811_457,
    "labelled": 172_950,
    "official_train": 54_355,
    "official_test": 118_595,
    "per_class": EXPECTED_CLASS_COUNTS,
}

_SPLIT_NAMES = {"Training": "train", "Test": "test"}

# Module paths used by the pandas version that wrote LSWMD.pkl, mapped to current ones.
_LEGACY_MODULES = {
    "pandas.indexes": "pandas.core.indexes",
    "pandas.indexes.base": "pandas.core.indexes.base",
    "pandas.indexes.range": "pandas.core.indexes.range",
    "pandas.indexes.numeric": "pandas.core.indexes.base",
    "pandas.indexes.frozen": "pandas.core.indexes.frozen",
}
# Index classes removed in pandas 2.0; a plain Index holds the same values.
_REMOVED_INDEX_CLASSES = {"Int64Index", "UInt64Index", "Float64Index"}


@dataclass
class WaferTable:
    """All wafers of WM-811K in a pandas-free layout.

    Attributes:
        maps: One ``uint8`` array per wafer (variable shape).
        lot: Lot name per wafer, e.g. ``"lot1"``.
        wafer_index: Position of the wafer within its lot (1-25).
        die_size: Number of dies on the wafer, as recorded in the dataset.
        official_split: ``"train"``, ``"test"`` or ``""`` (unlabelled).
        label: Index into :data:`CLASSES`, or :data:`UNLABELLED`.
    """

    maps: list[np.ndarray]
    lot: np.ndarray
    wafer_index: np.ndarray
    die_size: np.ndarray
    official_split: np.ndarray
    label: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.maps)
        for name in ("lot", "wafer_index", "die_size", "official_split", "label"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, maps has {n}")

    def __len__(self) -> int:
        return len(self.maps)

    @property
    def labelled(self) -> np.ndarray:
        """Boolean mask of wafers that carry a defect label."""
        return self.label != UNLABELLED

    def summary(self) -> dict[str, Any]:
        """Counts comparable with :data:`EXPECTED_COUNTS`."""
        labels = self.label[self.labelled]
        return {
            "total": len(self),
            "labelled": int(self.labelled.sum()),
            "official_train": int((self.official_split == "train").sum()),
            "official_test": int((self.official_split == "test").sum()),
            "per_class": {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)},
            "lots": len(np.unique(self.lot)),
        }


def check_against_published(summary: dict[str, Any]) -> list[str]:
    """Return human-readable mismatches between ``summary`` and the published counts."""
    problems = []
    for key in ("total", "labelled", "official_train", "official_test"):
        if summary[key] != EXPECTED_COUNTS[key]:
            problems.append(f"{key}: got {summary[key]}, expected {EXPECTED_COUNTS[key]}")
    for cls, expected in EXPECTED_CLASS_COUNTS.items():
        got = summary["per_class"].get(cls)
        if got != expected:
            problems.append(f"class {cls}: got {got}, expected {expected}")
    return problems


class _LegacyUnpickler(pickle.Unpickler):
    """Unpickler that maps pre-1.0 pandas module paths onto the installed pandas."""

    def find_class(self, module: str, name: str) -> Any:
        if name in _REMOVED_INDEX_CLASSES and module.startswith("pandas"):
            return pd.Index
        module = _LEGACY_MODULES.get(module, module)
        # Defer to the base class: it applies Python 2 -> 3 renames (``__builtin__`` ->
        # ``builtins``, ``copy_reg`` -> ``copyreg``, ...) when fix_imports is on.
        # LSWMD.pkl was written by Python 2, so bypassing it breaks unpickling.
        return super().find_class(module, name)


def read_lswmd(path: str | Path) -> pd.DataFrame:
    """Read ``LSWMD.pkl`` with the installed pandas.

    Tries :func:`pandas.read_pickle` first (which has its own compatibility layer),
    then a remapping unpickler. If both fail, convert the file once in an environment
    with an older pandas; see ``docs/data.md``.
    """
    path = Path(path)
    try:
        return pd.read_pickle(path)
    except (ImportError, AttributeError, TypeError, pickle.UnpicklingError) as first_error:
        sys.modules.setdefault("pandas.indexes", importlib.import_module("pandas.core.indexes"))
        try:
            with path.open("rb") as f:
                df = _LegacyUnpickler(f, encoding="latin1", fix_imports=True).load()
        except Exception as second_error:
            raise RuntimeError(
                f"Could not unpickle {path} with pandas {pd.__version__}. Convert it once "
                "in an environment with pandas<2 (see docs/data.md). "
                f"First error: {first_error!r}; second error: {second_error!r}"
            ) from second_error
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{path} does not contain a DataFrame") from first_error
        return df


def _unwrap(value: Any) -> str:
    """Turn ``array([['Center']])``, ``'Center'`` or an empty array into a string."""
    if isinstance(value, str):
        return value.strip()
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    return str(arr.ravel()[0]).strip()


def from_dataframe(df: pd.DataFrame) -> WaferTable:
    """Convert the raw DataFrame into a :class:`WaferTable`."""
    required = {"waferMap", "dieSize", "lotName", "waferIndex", "trianTestLabel", "failureType"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"LSWMD frame is missing columns: {sorted(missing)}")

    maps = []
    for i, raw in enumerate(df["waferMap"]):
        m = np.asarray(raw)
        if m.ndim != 2:
            raise ValueError(f"wafer {i}: expected a 2-D map, got shape {m.shape}")
        # Validate before casting: a cast to uint8 would turn 1.5 into 1 and 256 into 0.
        if not np.isin(m, (0, 1, 2)).all():
            raise ValueError(f"wafer {i}: map values must be in {{0, 1, 2}}")
        maps.append(np.ascontiguousarray(m, dtype=np.uint8))

    failure = [_unwrap(v) for v in df["failureType"]]
    unknown = sorted({f for f in failure if f and f not in CLASS_TO_INDEX})
    if unknown:
        raise ValueError(f"unknown failure types: {unknown}")
    label = np.array([CLASS_TO_INDEX.get(f, UNLABELLED) for f in failure], dtype=np.int8)

    split = np.array([_SPLIT_NAMES.get(_unwrap(v), "") for v in df["trianTestLabel"]])
    return WaferTable(
        maps=maps,
        lot=np.array([str(v) for v in df["lotName"]], dtype=str),
        wafer_index=df["waferIndex"].to_numpy(dtype=np.float64).astype(np.int16),
        die_size=df["dieSize"].to_numpy(dtype=np.float64).astype(np.int32),
        official_split=split.astype("<U5"),
        label=label,
    )


def save_canonical(table: WaferTable, path: str | Path) -> None:
    """Store a :class:`WaferTable` as one ``.npz`` (maps flattened with offsets)."""
    shapes = np.array([m.shape for m in table.maps], dtype=np.int32).reshape(-1, 2)
    sizes = shapes.prod(axis=1).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    flat = (
        np.concatenate([m.ravel() for m in table.maps])
        if table.maps
        else np.zeros(0, dtype=np.uint8)
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        flat=flat,
        shapes=shapes,
        offsets=offsets,
        lot=table.lot.astype(str),
        wafer_index=table.wafer_index,
        die_size=table.die_size,
        official_split=table.official_split,
        label=table.label,
    )


def load_canonical(path: str | Path) -> WaferTable:
    """Inverse of :func:`save_canonical`."""
    with np.load(path, allow_pickle=False) as z:
        flat, shapes, offsets = z["flat"], z["shapes"], z["offsets"]
        maps = [
            flat[offsets[i] : offsets[i + 1]].reshape(tuple(shapes[i])) for i in range(len(shapes))
        ]
        return WaferTable(
            maps=maps,
            lot=z["lot"],
            wafer_index=z["wafer_index"],
            die_size=z["die_size"],
            official_split=z["official_split"],
            label=z["label"],
        )


def class_names(labels: Sequence[int]) -> list[str]:
    """Map integer labels back to class names (``"unlabelled"`` for -1)."""
    return [CLASSES[i] if i != UNLABELLED else "unlabelled" for i in labels]
