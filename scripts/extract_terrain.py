"""Extract static terrain fields (elevation + land-sea mask) from ARCO-ERA5 (T5).

Writes MyDrive/aml/static/elev.npy and static/lsm.npy (64 x 64 float32, normalized to [0, 1]).

    PYTHONPATH=src python scripts/extract_terrain.py
    PYTHONPATH=src python scripts/extract_terrain.py --overwrite --plot
"""
import argparse
import json

import numpy as np

from aml import data, paths, terrain


def save_check_figure(elev: np.ndarray, lsm: np.ndarray):
    """Save a quick-check side-by-side map of elevation and land-sea mask to figures/t5_terrain.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = [float(data.GRID_LON[0]), float(data.GRID_LON[-1]),
              float(data.GRID_LAT[0]), float(data.GRID_LAT[-1])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

    im0 = axes[0].imshow(elev, origin="lower", extent=extent, cmap="terrain", vmin=0, vmax=1)
    axes[0].set_title("Normalized Elevation (ARCO-ERA5)")
    axes[0].set_xlabel("Longitude (E)")
    axes[0].set_ylabel("Latitude (N)")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(lsm, origin="lower", extent=extent, cmap="YlGn", vmin=0, vmax=1)
    axes[1].set_title("Land-Sea Mask (ARCO-ERA5)")
    axes[1].set_xlabel("Longitude (E)")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    out = paths.figures_dir() / "t5_terrain.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--plot", action="store_true", help="also save figures/t5_terrain.png")
    a = p.parse_args()

    report = terrain.extract_from_arco(overwrite=a.overwrite)
    print(json.dumps(report, indent=2))
    if not (report["east_elev_gt_west"] and report["north_lsm_gt_south"]):
        raise SystemExit("ORIENTATION CHECK FAILED: terrain may be flipped, inspect before training.")
    if a.plot:
        static = terrain.load_static()
        save_check_figure(static[0], static[1])
    print("done; terrain orientation ok")


if __name__ == "__main__":
    main()
# done
