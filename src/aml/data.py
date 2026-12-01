"""Loading, transform, inverse, subsets and Dataset (CLAUDE.md section 4). Owner: T1.

Grid: 64 x 64 at 0.1 deg, lat 33.0-39.3 N (south to north), lon 124.5-130.8 E.
Units on disk: mm/h float32. Arrays are loaded with mmap_mode="r" (about 1.2 GB each).
Transforms accept numpy arrays or torch tensors.
"""
import numpy as np
import torch

from aml import paths

MAX_MMH = 75.0  # PARDIG cap; ERA5 input is clipped here too
LOG_MAX = float(np.log1p(MAX_MMH))
WET_FRAC = 0.05  # wet hour: >= 5% of pixels ...
WET_THRESH = 0.1  # ... with PARDIG >= 0.1 mm/h
DRY_KEEP = 0.10  # training subset keeps 10% of dry hours
N_EVAL_WET = 1000
FLOOD_START = np.datetime64("2023-07-13T00:00")
FLOOD_END = np.datetime64("2023-07-16T23:00")  # inclusive
SEED = 42
SPLITS = ("train", "val", "test")
SPLIT_YEARS = {"train": range(2016, 2022), "val": range(2022, 2023), "test": range(2023, 2024)}
GRID_LAT = np.round(33.0 + 0.1 * np.arange(64), 1)  # south to north
GRID_LON = np.round(124.5 + 0.1 * np.arange(64), 1)


def _xp(a):
    return torch if torch.is_tensor(a) else np


# ---------------------------------------------------------------- transforms

def to_model_space(mm_h):
    """z = log1p(mm_h) / log1p(75), range 0 to 1. Input is clipped to [0, 75] first."""
    xp = _xp(mm_h)
    return xp.log1p(xp.clip(mm_h, 0.0, MAX_MMH)) / LOG_MAX


def from_model_space(z):
    """Inverse of to_model_space, clamped to >= 0 mm/h."""
    xp = _xp(z)
    return xp.clip(xp.expm1(z * LOG_MAX), 0.0, None)


def to_diffusion_space(z):
    """Diffusion only: 2 * z - 1, range -1 to 1."""
    return 2.0 * z - 1.0


def from_diffusion_space(u):
    """Inverse of to_diffusion_space."""
    return (u + 1.0) / 2.0


# ---------------------------------------------------------------- subsets

def is_wet(y_mmh: np.ndarray) -> np.ndarray:
    """(N, 64, 64) mm/h -> (N,) bool. Wet = at least 5% of pixels >= 0.1 mm/h."""
    return (np.asarray(y_mmh) >= WET_THRESH).mean(axis=(-2, -1)) >= WET_FRAC


def training_subset(y_mmh: np.ndarray, seed: int = SEED) -> np.ndarray:
    """All wet hours plus a random 10% of dry hours. Sorted int64 indices."""
    wet = is_wet(y_mmh)
    dry_idx = np.flatnonzero(~wet)
    rng = np.random.default_rng(seed)
    keep_dry = rng.choice(dry_idx, size=int(round(DRY_KEEP * len(dry_idx))), replace=False)
    return np.sort(np.concatenate([np.flatnonzero(wet), keep_dry])).astype(np.int64)


def eval_subset(y_mmh: np.ndarray, t: np.ndarray, n_wet: int = N_EVAL_WET,
                seed: int = SEED) -> np.ndarray:
    """1,000 random wet hours (seed 42) plus every hour of 2023-07-13..16 that is in t.

    The flood hours only exist in the test split, so val gets 1,000 wet hours only.
    Sorted, unique int64 indices.
    """
    wet_idx = np.flatnonzero(is_wet(y_mmh))
    rng = np.random.default_rng(seed)
    pick = rng.choice(wet_idx, size=min(n_wet, len(wet_idx)), replace=False)
    t = np.asarray(t).astype("datetime64[m]")
    flood = np.flatnonzero((t >= FLOOD_START) & (t <= FLOOD_END))
    return np.unique(np.concatenate([pick, flood])).astype(np.int64)


# ---------------------------------------------------------------- loading

def load_split(split: str, allow_test: bool = False):
    """Return (X, Y, t) for split, X and Y memory-mapped.

    The test split (2023) is locked: pass allow_test=True only on Day 7 after the freeze.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("Test split is locked until Day 7 (CLAUDE.md section 4).")
    X = np.load(paths.split_file("X", split), mmap_mode="r")
    Y = np.load(paths.split_file("Y", split), mmap_mode="r")
    t = np.load(paths.split_file("t", split))
    return X, Y, t


def load_fixtures():
    """48 h sample (2023-07-14..15 UTC) for local integration tests: X, Y, t, lat, lon."""
    f = paths.FIXTURES
    return tuple(np.load(f / name) for name in
                 ("X_48h.npy", "Y_48h.npy", "t_48h.npy", "lat.npy", "lon.npy"))


class DownscalingDataset(torch.utils.data.Dataset):
    """Yields (x, y) in model space as float32 tensors of shape (1, 64, 64).

    X, Y: (N, 64, 64) mm/h arrays (memory-mapped is fine). indices: subset to use.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, indices=None):
        self.X, self.Y = X, Y
        self.indices = np.arange(len(X)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        x = to_model_space(np.asarray(self.X[j], dtype=np.float32))
        y = to_model_space(np.asarray(self.Y[j], dtype=np.float32))
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None]
