"""Load the prepared Carinthia cache and folds (written by ``prepare_carinthia.py``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reliable_adc.sem.splits import CLOSED_LABELS, Fold, closed_index, fingerprint

CLASS_NAMES = tuple(f"class{k}" for k in CLOSED_LABELS)


@dataclass
class SemArrays:
    x: np.ndarray  # (n, s, s) uint8
    label: np.ndarray  # published labels 1-6
    name: np.ndarray
    group: np.ndarray
    mask: np.ndarray | None

    @property
    def y(self) -> np.ndarray:
        """Closed-set index 0-3, or -1 for the rare (novel) classes."""
        return closed_index(self.label)


def load_arrays(path: Path) -> SemArrays:
    with np.load(path) as z:
        return SemArrays(
            x=z["x"],
            label=z["label"],
            name=z["name"],
            group=z["group"],
            mask=z["mask"] if "mask" in z.files else None,
        )


def load_folds(path: Path, arrays: SemArrays) -> list[Fold]:
    with np.load(path) as z:
        if str(z["fingerprint"]) != fingerprint([str(n) for n in arrays.name]):
            raise ValueError(f"{path} was built for different data than the arrays file")
        n = sum(1 for k in z.files if k.endswith("_train"))
        return [
            Fold(k, z[f"f{k}_train"], z[f"f{k}_val"], z[f"f{k}_test"], z[f"f{k}_novel"])
            for k in range(n)
        ]
