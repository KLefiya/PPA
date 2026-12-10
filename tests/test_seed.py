import random

import numpy as np
import pytest

from reliable_adc.utils.seed import seed_everything


def _draw() -> tuple[float, float]:
    return random.random(), float(np.random.rand())  # noqa: NPY002 - global RNG on purpose


def test_seed_everything_is_reproducible():
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    assert _draw() == first


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        seed_everything(-1)
