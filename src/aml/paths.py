"""All Drive paths in one place (CLAUDE.md sections 4 and 7). Owner: T1.

No other module may hard-code a Drive path. Paths are plain Path objects: importing this
module never touches Drive. Set the env var AML_ROOT to point somewhere else (tests use a
temp dir).
"""
import os
from pathlib import Path

DEFAULT_ROOT = "/content/drive/MyDrive/aml"
REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"


def root() -> Path:
    """MyDrive/aml/ on Colab, or $AML_ROOT if set. Read at call time so tests can override."""
    return Path(os.environ.get("AML_ROOT", DEFAULT_ROOT))


def raw_monthly_dir() -> Path:
    """Day 1 output: one merged ERA5 + PARDIG .npz per month."""
    return root() / "ERA5_PARADIG_2016_2023"


def data_dir() -> Path:
    return root() / "data"


def static_dir() -> Path:
    return root() / "static"


def split_file(kind: str, split: str) -> Path:
    """kind in {"X", "Y", "t"}, split in {"train", "val", "test"}."""
    return data_dir() / f"{kind}_{split}.npy"


def idx_train_path() -> Path:
    return data_dir() / "idx_train.npy"


def eval_idx_path(split: str) -> Path:
    """Fixed evaluation subset for a split (decided Day 2: one file per split)."""
    return data_dir() / f"eval_idx_{split}.npy"


def checkpoint_dir(model: str) -> Path:
    """checkpoints/{model}/ containing last.pt and best.pt."""
    return root() / "checkpoints" / model


def preds_path(model: str, split: str) -> Path:
    """preds/{model}_{split}.npy, shape (N_eval, M, 64, 64) float16 mm/h."""
    return root() / "preds" / f"{model}_{split}.npy"


def metrics_path(model: str, split: str) -> Path:
    """metrics/{model}_{split}.json."""
    return root() / "metrics" / f"{model}_{split}.json"


def figures_dir() -> Path:
    return root() / "figures"
