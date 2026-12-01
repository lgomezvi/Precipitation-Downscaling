"""All Drive paths in one place (CLAUDE.md sections 4 and 7). Owner: T1.

No other module may hard-code a Drive path.
"""
from pathlib import Path

ROOT: Path  # MyDrive/aml/ on Colab; TODO(T1): define, allow override via env var for tests.
DATA: Path
STATIC: Path
CHECKPOINTS: Path
PREDS: Path
METRICS: Path


def checkpoint_dir(model: str) -> Path:
    """checkpoints/{model}/ containing last.pt and best.pt."""
    raise NotImplementedError


def preds_path(model: str, split: str) -> Path:
    """preds/{model}_{split}.npy, shape (N_eval, M, 64, 64) float16 mm/h."""
    raise NotImplementedError


def metrics_path(model: str, split: str) -> Path:
    """metrics/{model}_{split}.json."""
    raise NotImplementedError
