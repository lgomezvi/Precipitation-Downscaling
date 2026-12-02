"""Standard figures (CLAUDE.md section 8). Owner: T1, extended by later tickets.

T1 figure (ERA5 = bilinear baseline / U-Net / PARDIG for the 3 wettest val eval hours):
    PYTHONPATH=src python -m aml.plots --t1
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402

from aml import data, paths  # noqa: E402

LEVELS = [0.1, 0.5, 1, 2, 5, 10, 20, 50, 75]
CMAP = plt.get_cmap("turbo").with_extremes(under="white")
NORM = BoundaryNorm(LEVELS, CMAP.N, extend="both")
EXTENT = [data.GRID_LON[0] - 0.05, data.GRID_LON[-1] + 0.05,
          data.GRID_LAT[0] - 0.05, data.GRID_LAT[-1] + 0.05]


def _show(ax, field, title=None):
    im = ax.imshow(field, origin="lower", extent=EXTENT, cmap=CMAP, norm=NORM)
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return im


def _finish(fig, im, out_path):
    fig.colorbar(im, ax=fig.axes, shrink=0.8, label="mm/h")
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
    return fig


def plot_panels(era5, preds: dict, truth, times, out_path=None):
    """Rows = hours; columns = ERA5, each model in preds (name -> (n, 64, 64)), PARDIG."""
    cols = [("ERA5 (bilinear)", era5), *preds.items(), ("PARDIG", truth)]
    n = len(truth)
    fig, axes = plt.subplots(n, len(cols), figsize=(2.4 * len(cols), 2.4 * n), squeeze=False)
    for r in range(n):
        for c, (name, arr) in enumerate(cols):
            im = _show(axes[r, c], arr[r], name if r == 0 else None)
        axes[r, 0].set_ylabel(str(np.datetime_as_string(times[r], unit="h")), fontsize=8)
    return _finish(fig, im, out_path)


def plot_members(members, truth, out_path=None, n_show: int = 4):
    """One hour: the first n_show ensemble members (M, 64, 64) next to the truth."""
    k = min(n_show, len(members))
    fig, axes = plt.subplots(1, k + 1, figsize=(2.4 * (k + 1), 2.6), squeeze=False)
    for i in range(k):
        im = _show(axes[0, i], members[i], f"member {i + 1}")
    _show(axes[0, k], truth, "PARDIG")
    return _finish(fig, im, out_path)


def plot_spectra(metrics_list, out_path=None):
    """Power spectra from metrics JSON dicts; truth drawn once in black."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, m in enumerate(metrics_list):
        s = m["spectrum"]
        if i == 0:
            ax.loglog(s["wavenumber"], s["power_true"], "k-", lw=2, label="PARDIG")
        ax.loglog(s["wavenumber"], s["power_pred"], "--", label=m["model"])
    ax.set_xlabel("wavenumber (cycles per 6.4 deg)")
    ax.set_ylabel("power")
    ax.legend()
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
    return fig


def t1_figure(n_hours: int = 3):
    """ERA5 (= bilinear baseline) / U-Net / PARDIG for the n wettest val eval hours."""
    X, Y, t = data.load_split("val")
    eidx = np.load(paths.eval_idx_path("val"))
    unet = np.load(paths.preds_path("unet", "val")).astype(np.float32)[:, 0]
    y = np.asarray(Y[eidx])
    pick = np.sort(np.argsort(y.mean(axis=(1, 2)))[-n_hours:])
    out = paths.figures_dir() / "t1_val_panels.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_panels(np.asarray(X[eidx[pick]]), {"U-Net": unet[pick]}, y[pick], t[eidx[pick]], out)
    print(f"wrote {out}")


def t2_figure():
    """T2: 4 diffusion members next to PARDIG for the wettest val hour, plus spectra."""
    import json
    _, Y, _ = data.load_split("val")
    eidx = np.load(paths.eval_idx_path("val"))
    diff = np.load(paths.preds_path("diffusion", "val")).astype(np.float32)
    y = np.asarray(Y[eidx])
    i = int(np.argmax(y.mean(axis=(1, 2))))
    fig_dir = paths.figures_dir()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_m = fig_dir / "t2_val_members.png"
    plot_members(diff[i], y[i], out_m, n_show=4)
    print(f"wrote {out_m}")
    ms = [json.loads(paths.metrics_path(m, "val").read_text())
          for m in ("bilinear", "unet", "diffusion") if paths.metrics_path(m, "val").exists()]
    if ms:
        out_s = fig_dir / "t2_val_spectra.png"
        plot_spectra(ms, out_s)
        print(f"wrote {out_s}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--t1", action="store_true", help="T1 panel figure")
    p.add_argument("--t2", action="store_true", help="T2 member and spectra figures")
    a = p.parse_args()
    if a.t1:
        t1_figure()
    if a.t2:
        t2_figure()


if __name__ == "__main__":
    main()
