"""Fixed-size arrays ready for training, plus the metadata the splits need."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.data.dedup import DedupReport, find_duplicates
from reliable_adc.data.preprocess import Strategy, die_counts, resize_all
from reliable_adc.data.wm811k import WaferTable


@dataclass
class WaferArrays:
    """Labelled wafers resized to ``(N, S, S)``, row-aligned with their metadata.

    ``source_index`` points back into the canonical :class:`WaferTable`, so any
    result can be traced to the original wafer. ``die_count``, ``fail_count`` and
    the original shape are kept for the shortcut audit (can a model score well from
    layout or failure count alone?).
    """

    x: np.ndarray
    y: np.ndarray
    lot: np.ndarray
    wafer_index: np.ndarray
    official_split: np.ndarray
    die_count: np.ndarray
    fail_count: np.ndarray
    orig_height: np.ndarray
    orig_width: np.ndarray
    source_index: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.x)
        for f in fields(self):
            if len(getattr(self, f.name)) != n:
                raise ValueError(f"{f.name} has {len(getattr(self, f.name))} rows, x has {n}")

    def __len__(self) -> int:
        return len(self.x)

    def subset(self, idx: np.ndarray) -> WaferArrays:
        return WaferArrays(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def save(self, path: str | Path, **attrs: Any) -> None:
        """Save arrays; ``attrs`` (strings or numbers) are stored as ``meta_<key>``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {f.name: getattr(self, f.name) for f in fields(self)}
        payload.update({f"meta_{k}": np.asarray(v) for k, v in attrs.items()})
        np.savez_compressed(path, **payload)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path) -> WaferArrays:
        with np.load(path, allow_pickle=False) as z:
            return cls(**{f.name: z[f.name] for f in fields(cls)})


def build_arrays(
    table: WaferTable,
    size: int,
    strategy: Strategy,
    *,
    dedup: bool = True,
) -> tuple[WaferArrays, DedupReport | None]:
    """Select labelled wafers, optionally apply the dedup policy, and resize."""
    idx = np.flatnonzero(table.labelled)
    report = None
    if dedup:
        maps = [table.maps[i] for i in idx]
        report = find_duplicates(maps, table.label[idx], table.official_split[idx])
        idx = idx[report.keep_mask()]
    maps = [table.maps[i] for i in idx]
    dies, fails = die_counts(maps)
    shapes = np.array([m.shape for m in maps], dtype=np.int16).reshape(-1, 2)
    arrays = WaferArrays(
        x=resize_all(maps, size, strategy),
        y=table.label[idx].astype(np.int64),
        lot=table.lot[idx],
        wafer_index=table.wafer_index[idx],
        official_split=table.official_split[idx],
        die_count=dies,
        fail_count=fails,
        orig_height=shapes[:, 0],
        orig_width=shapes[:, 1],
        source_index=idx.astype(np.int64),
    )
    return arrays, report
