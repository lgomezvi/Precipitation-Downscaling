"""Shared fixtures: synthetic (4, 64, 64) mm/h tensors. No GPU, no Drive, < 60 s total."""
import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def fake_mmh(rng):
    """(4, 64, 64) float32 rainfall in mm/h, mostly dry with some rain."""
    x = rng.gamma(0.3, 2.0, size=(4, 64, 64)).astype(np.float32)
    return np.clip(x, 0, 75)
# done
