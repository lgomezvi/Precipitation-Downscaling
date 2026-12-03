"""preds/{model}_{split}.npy -> metrics/{model}_{split}.json (CLAUDE.md section 4). Owner: T1.

Reads only preds/*.npy and the truth; never imports a model module.
    PYTHONPATH=src python -m aml.eval --model unet --split val
    PYTHONPATH=src python -m aml.eval --model bilinear --split val   # also writes its preds
"""
import argparse
import json
import math
import subprocess

import numpy as np

from aml import data, metrics, paths

CHECKPOINTS = {"bilinear": None, "mixed": "mixed(diffusion+gan)"}  # models without a single checkpoint


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=paths.REPO, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _clean(x):
    """NaN -> None so the JSON is valid; numpy -> python."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    x = float(x)
    return None if math.isnan(x) else x


def compute_metrics(pred: np.ndarray, truth: np.ndarray, model: str, split: str,
                    checkpoint=None) -> dict:
    """pred (N, M, 64, 64), truth (N, 64, 64), both mm/h -> metrics JSON dict."""
    pred = np.clip(np.asarray(pred, dtype=np.float32), 0, None)
    truth = np.asarray(truth, dtype=np.float32)
    wet = data.is_wet(truth)
    k, p_pred = metrics.power_spectrum(pred[:, 0])  # one member per hour
    _, p_true = metrics.power_spectrum(truth)
    m = pred.shape[1]
    return {
        "model": model, "split": split, "n_hours": int(len(truth)), "n_wet_hours": int(wet.sum()),
        "n_members": int(m), "checkpoint": checkpoint, "git_commit": git_commit(),
        "all": _clean(metrics.summary(pred, truth)),
        "wet": _clean(metrics.summary(pred[wet], truth[wet])),
        "spectrum": {"wavenumber": k.tolist(), "power_pred": _clean(p_pred),
                     "power_true": _clean(p_true)},
        "rank_hist": _clean(metrics.rank_hist(pred, truth)) if m > 1 else [],
    }


def write_bilinear_preds(split: str, allow_test: bool = False) -> None:
    """Bilinear ERA5 baseline: X is already ERA5 bilinearly interpolated to 0.1 deg."""
    X, _, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    out = paths.preds_path("bilinear", split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.clip(np.asarray(X[eidx]), 0, data.MAX_MMH)[:, None].astype(np.float16))


def write_mixed_preds(split: str) -> None:
    """Mixed 20-member ensemble (open decision 3): concat diffusion + gan preds along members."""
    p_diff = np.load(paths.preds_path("diffusion", split))
    p_gan = np.load(paths.preds_path("gan", split))
    if p_diff.shape[0] != p_gan.shape[0] or p_diff.shape[2:] != p_gan.shape[2:]:
        raise ValueError(f"cannot mix diffusion {p_diff.shape} and gan {p_gan.shape}")
    out = paths.preds_path("mixed", split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.concatenate([p_diff, p_gan], axis=1).astype(np.float16))


def evaluate(model: str, split: str, allow_test: bool = False) -> dict:
    """Score preds/{model}_{split}.npy on the split's eval subset and write the JSON."""
    if model == "bilinear":
        write_bilinear_preds(split, allow_test)
    elif model == "mixed":
        write_mixed_preds(split)
    _, Y, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    pred = np.load(paths.preds_path(model, split)).astype(np.float32)
    if len(pred) != len(eidx):
        raise ValueError(f"preds have {len(pred)} hours, eval subset has {len(eidx)}")
    ckpt = CHECKPOINTS.get(model, f"checkpoints/{model}/best.pt")
    result = compute_metrics(pred, np.asarray(Y[eidx]), model, split, ckpt)
    out = paths.metrics_path(model, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    print(json.dumps({k: result[k] for k in ("model", "split", "n_hours", "all", "wet")}, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val", choices=data.SPLITS)
    p.add_argument("--allow-test", action="store_true", help="Day 7 only")
    a = p.parse_args()
    evaluate(a.model, a.split, a.allow_test)


if __name__ == "__main__":
    main()
