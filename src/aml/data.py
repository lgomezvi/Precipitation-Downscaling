"""Loading, transform, inverse, Dataset classes (CLAUDE.md section 4). Owner: T1.

Grid: 64 x 64 at 0.1 deg, lat 33.0-39.3 N (south to north), lon 124.5-130.8 E.
Units on disk: mm/h float32. Load large arrays with np.load(path, mmap_mode="r").
"""
import numpy as np

MAX_MMH = 75.0  # PARDIG cap; ERA5 input is clipped here too.
WET_FRAC = 0.05  # wet hour: >= 5% of pixels with PARDIG >= WET_THRESH
WET_THRESH = 0.1  # mm/h
SEED = 42


def to_model_space(mm_h: np.ndarray) -> np.ndarray:
    """z = log1p(mm_h) / log1p(75), range 0 to 1."""
    raise NotImplementedError


def from_model_space(z: np.ndarray) -> np.ndarray:
    """Inverse of to_model_space, clamped to >= 0 mm/h."""
    raise NotImplementedError


def to_diffusion_space(z: np.ndarray) -> np.ndarray:
    """Diffusion only: 2 * z - 1, range -1 to 1."""
    raise NotImplementedError


def from_diffusion_space(u: np.ndarray) -> np.ndarray:
    """Inverse of to_diffusion_space."""
    raise NotImplementedError


def is_wet(y_mmh: np.ndarray) -> np.ndarray:
    """(N, 64, 64) -> (N,) bool, wet-hour rule."""
    raise NotImplementedError


def load_split(split: str):
    """Return (X, Y, t) memory-mapped for split in {"train", "val", "test"}."""
    raise NotImplementedError


class DownscalingDataset:
    """torch Dataset yielding (x, y) in model space, shape (1, 64, 64) each."""

    def __init__(self, split: str, indices=None):
        raise NotImplementedError
