"""Build the frozen data/ files from the Day 1 monthly merges (CLAUDE.md section 4). T1 only.

Input: MyDrive/aml/ERA5_PARADIG_2016_2023/*.npz, one per month, each holding the ERA5 and
PARDIG fields (time, 64, 64) in mm/h plus the times. Key names are detected: "X"/"era5",
"Y"/"pardig", "time"/"t". Optional "latitude"/"lat" is used to fix a north-to-south flip.

Output (MyDrive/aml/data/):
    X_{train,val,test}.npy  Y_{train,val,test}.npy  t_{train,val,test}.npy
    idx_train.npy  eval_idx_val.npy  eval_idx_test.npy

    PYTHONPATH=src python scripts/build_dataset.py            # refuses to overwrite
    PYTHONPATH=src python scripts/build_dataset.py --overwrite
"""
import argparse
from pathlib import Path

import numpy as np

from aml import data, paths

KEYS = {"X": ("X", "era5"), "Y": ("Y", "pardig"), "t": ("time", "t"),
        "lat": ("latitude", "lat")}


def _get(npz, kind):
    for k in KEYS[kind]:
        if k in npz.files:
            return npz[k]
    if kind == "lat":
        return None
    raise KeyError(f"none of {KEYS[kind]} in {npz.files}")


def load_month(path: Path):
    """One monthly .npz -> (X, Y, t) float32 mm/h, south-to-north, datetime64[ns]."""
    with np.load(path, allow_pickle=False) as z:
        X, Y = _get(z, "X").astype(np.float32), _get(z, "Y").astype(np.float32)
        t, lat = _get(z, "t").astype("datetime64[ns]"), _get(z, "lat")
    if X.shape != Y.shape or X.shape[1:] != (64, 64) or len(t) != len(X):
        raise ValueError(f"{path.name}: bad shapes X{X.shape} Y{Y.shape} t{t.shape}")
    if lat is not None:
        lat = np.asarray(lat, dtype=np.float64)
        if lat[0] > lat[-1]:  # north to south -> flip
            X, Y, lat = X[:, ::-1], Y[:, ::-1], lat[::-1]
        if not np.allclose(lat, data.GRID_LAT, atol=1e-3):
            raise ValueError(f"{path.name}: latitude does not match the contract grid")
    return np.ascontiguousarray(X), np.ascontiguousarray(Y), t


def clean(X, Y, t):
    """Sort, de-duplicate, drop hours with NaN, clamp to [0, 75] mm/h. Prints what it did."""
    order = np.argsort(t, kind="stable")
    X, Y, t = X[order], Y[order], t[order]
    keep = np.ones(len(t), bool)
    keep[1:] = t[1:] != t[:-1]
    n_dup = int((~keep).sum())
    bad = np.isnan(X).any((1, 2)) | np.isnan(Y).any((1, 2))
    keep &= ~bad
    X = np.clip(np.nan_to_num(X[keep]), 0, data.MAX_MMH)
    Y = np.clip(np.nan_to_num(Y[keep]), 0, data.MAX_MMH)
    print(f"  dropped {n_dup} duplicate hours and {int(bad.sum())} hours with NaN")
    return X, Y, t[keep]


def build(raw_dir: Path, out_dir: Path, overwrite: bool = False) -> dict:
    files = sorted(Path(raw_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz files in {raw_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "X_train.npy").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already has data files; pass --overwrite")

    months = [load_month(f) for f in files]
    print(f"read {len(files)} monthly files")
    X = np.concatenate([m[0] for m in months])
    Y = np.concatenate([m[1] for m in months])
    t = np.concatenate([m[2] for m in months])
    del months
    if Y.max() < 0.1:
        raise ValueError("PARDIG max < 0.1: still in m/h? (CLAUDE.md known traps)")
    X, Y, t = clean(X, Y, t)

    years = t.astype("datetime64[Y]").astype(int) + 1970
    report = {}
    for split, yrs in data.SPLIT_YEARS.items():
        sel = np.isin(years, list(yrs))
        Xs, Ys, ts = X[sel], Y[sel], t[sel]
        np.save(out_dir / f"X_{split}.npy", Xs)
        np.save(out_dir / f"Y_{split}.npy", Ys)
        np.save(out_dir / f"t_{split}.npy", ts)
        eidx = data.eval_subset(Ys, ts)
        np.save(out_dir / f"eval_idx_{split}.npy", eidx)
        wet = data.is_wet(Ys)
        report[split] = {"n_hours": int(len(ts)), "n_wet": int(wet.sum()),
                         "n_eval": int(len(eidx)),
                         "first": str(ts[0]) if len(ts) else None,
                         "last": str(ts[-1]) if len(ts) else None,
                         "mean_era5": float(Xs.mean()) if len(ts) else None,
                         "mean_pardig": float(Ys.mean()) if len(ts) else None}
        if split == "train":
            idx = data.training_subset(Ys)
            np.save(out_dir / "idx_train.npy", idx)
            report[split]["n_train_subset"] = int(len(idx))
        print(f"  {split}: {report[split]}")
    report["alignment"] = alignment_check(X, Y, t)
    return report


def alignment_check(X, Y, t) -> dict:
    """2023-07-15T00 UTC should show the rain band over central Korea, peak about 12 mm/h."""
    hit = np.flatnonzero(t == np.datetime64("2023-07-15T00"))
    if not len(hit):
        print("  alignment: 2023-07-15T00 not present, skipped")
        return {"present": False}
    i = int(hit[0])
    rows, cols = np.nonzero(Y[i] >= 1.0)
    res = {"present": True, "peak_mmh": float(Y[i].max()),
           "rain_lat": float(data.GRID_LAT[rows].mean()) if len(rows) else None,
           "rain_lon": float(data.GRID_LON[cols].mean()) if len(cols) else None,
           "corr_era5_pardig": float(np.corrcoef(X[i].ravel(), Y[i].ravel())[0, 1])}
    res["ok"] = bool(len(rows) and 36.0 < res["rain_lat"] < 38.0 and 126.5 < res["rain_lon"] < 129.0
                     and res["corr_era5_pardig"] > 0.3)
    print(f"  alignment 2023-07-15T00: {res}")
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    report = build(paths.raw_monthly_dir(), paths.data_dir(), a.overwrite)
    if not report["alignment"].get("ok"):
        raise SystemExit("ALIGNMENT CHECK FAILED: do not use these files, tell the human.")
    print("done; alignment ok")


if __name__ == "__main__":
    main()
