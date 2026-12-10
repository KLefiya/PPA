"""Batching, input encoding and augmentation for the CNN."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

N_STATES = 3  # 0 no die, 1 pass, 2 fail


def one_hot(maps: torch.Tensor) -> torch.Tensor:
    """``(..., H, W)`` uint8 maps -> ``(..., 3, H, W)`` float one-hot channels.

    One-hot input keeps "no die", "pass" and "fail" as separate channels instead of
    pretending they lie on a line (0 < 1 < 2), which a single scaled channel would.
    """
    out = torch.nn.functional.one_hot(maps.long(), N_STATES)
    return out.movedim(-1, -3).float()


def random_dihedral(maps: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply one random element of the dihedral group D4 to each map in a batch.

    Rotations by 90 degrees and flips keep a pattern's distance from the wafer
    centre, so Center, Edge-Ring, Edge-Loc and Loc stay what they are. Translations
    and crops are not used: they would move a Loc pattern to the edge.
    """
    k = torch.randint(0, 4, (maps.shape[0],), generator=generator).to(maps.device)
    flip = torch.randint(0, 2, (maps.shape[0],), generator=generator).bool().to(maps.device)
    out = maps.clone()
    for r in range(4):
        sel = k == r
        if sel.any():
            out[sel] = torch.rot90(out[sel], r, dims=(-2, -1))
    out[flip] = torch.flip(out[flip], dims=(-1,))
    return out


class DeviceBatcher:
    """Keeps a whole split on the training device and serves shuffled batches.

    The labelled set is ~0.7 GB as ``uint8`` at 64x64, small enough to sit in GPU
    memory, so a DataLoader with worker processes would only add overhead. One-hot
    encoding and augmentation run on the batch, on the device.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        index: np.ndarray,
        batch_size: int,
        device: torch.device,
    ) -> None:
        self.x = torch.from_numpy(np.ascontiguousarray(x[index])).to(device)
        self.y = torch.from_numpy(np.asarray(y[index], dtype=np.int64)).to(device)
        self.batch_size = batch_size
        self.device = device

    def __len__(self) -> int:
        return len(self.y)

    def n_batches(self) -> int:
        return (len(self) + self.batch_size - 1) // self.batch_size

    def batches(
        self, shuffle: bool, generator: torch.Generator | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        order = (
            torch.randperm(len(self), generator=generator).to(self.device)
            if shuffle
            else torch.arange(len(self), device=self.device)
        )
        for start in range(0, len(self), self.batch_size):
            idx = order[start : start + self.batch_size]
            yield self.x[idx], self.y[idx]
