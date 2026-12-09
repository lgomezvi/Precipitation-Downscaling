"""Generate the concrete-event model comparison figure & location-spread stats for slides.

Reads the frozen 2023 test predictions on Drive (CPU only, ~3 seconds, zero inference).
For a single rainfall hour (default: 2023-07-15T00:00 UTC, the Chungcheong flood hour),
prints peak intensity, heavy-rain area, and member-to-member peak-location spread (km),
and saves figures/slide_event_walkthrough.png (ERA5 / U-Net / PARDIG + 4 repeated samples
and spread maps for GAN and Residual Diffusion).

Usage:
    PYTHONPATH=src python scripts/event_walkthrough.py
    PYTHONPATH=src python scripts/event_walkthrough.py --time 2023-07-14T18:00
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aml import data, paths, plots

KM_PER_DEG_LAT = 111.32


def _peak_latlon(field: np.ndarray) -> tuple[float, float, float]:
    """Return (peak_mmh, lat_deg, lon_deg) of the maximum pixel in a (64, 64) field."""
    idx = int(np.argmax(field))
    r, c = divmod(idx, field.shape[1])
    return float(field[r, c]), float(data.GRID_LAT[r]), float(data.GRID_LON[c])


def _dist_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = (lat1 - lat2) * KM_PER_DEG_LAT
    dlon = (lon1 - lon2) * KM_PER_DEG_LAT * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return math.hypot(dlat, dlon)


def location_stats(members: np.ndarray) -> dict:
    """Compute peak intensity & member-to-member peak-location spread (km) for (M, 64, 64)."""
    peaks, lats, lons = zip(*(_peak_latlon(m) for m in members))
    peaks = np.asarray(peaks)
    lats, lons = np.asarray(lats), np.asarray(lons)
    mean_lat, mean_lon = float(lats.mean()), float(lons.mean())
    # RMS distance of member peaks from their centroid (km)
    dists_to_mean = [_dist_km(la, lo, mean_lat, mean_lon) for la, lo in zip(lats, lons)]
    rms_km = float(np.sqrt(np.mean(np.square(dists_to_mean))))
    # Max pairwise distance between any two members' peaks (km)
    max_pair_km = max(
        (_dist_km(lats[i], lons[i], lats[j], lons[j])
         for i in range(len(lats)) for j in range(i + 1, len(lats))),
        default=0.0,
    )
    return {
        "peak_mean_mmh": float(peaks.mean()),
        "peak_min_mmh": float(peaks.min()),
        "peak_max_mmh": float(peaks.max()),
        "centroid_lat": mean_lat,
        "centroid_lon": mean_lon,
        "peak_rms_shift_km": rms_km,
        "peak_max_pair_km": float(max_pair_km),
        "area_ge5_px": float((members >= 5.0).sum(axis=(1, 2)).mean()),
        "area_ge10_px": float((members >= 10.0).sum(axis=(1, 2)).mean()),
        "lats": lats,
        "lons": lons,
    }


def run(target_time: str = "2023-07-15T00:00", split: str = "test") -> dict:
    X, Y, t = data.load_split(split, allow_test=(split == "test"))
    eidx = np.load(paths.eval_idx_path(split))
    t_eval = np.asarray(t[eidx]).astype("datetime64[m]")
    target = np.datetime64(target_time, "m")
    hits = np.flatnonzero(t_eval == target)
    if not len(hits):
        raise ValueError(f"{target_time} not in eval_idx_{split}.npy")
    i = int(hits[0])

    era5 = np.asarray(X[eidx[i]], dtype=np.float32)
    truth = np.asarray(Y[eidx[i]], dtype=np.float32)

    loaded = {}
    for m in ("unet", "gan", "diffusion", "diffusion_residual"):
        p = paths.preds_path(m, split)
        if p.exists():
            loaded[m] = np.load(p, mmap_mode="r")[i].astype(np.float32)  # (M, 64, 64)

    print(f"=== Concrete Event Walkthrough: {target_time} UTC (split={split}, eval_i={i}) ===")
    print(f"{'Model':<20} {'M':>2} {'Peak(mm/h)':>16} {'MeanPeakLat/Lon':>17} "
          f"{'LocRMS(km)':>11} {'MaxPair(km)':>12} {'>=5mm(px)':>10} {'>=10mm(px)':>11}")
    print("-" * 105)

    report = {}
    for name, arr in [("ERA5 (bilinear)", era5[None]), ("PARDIG (truth)", truth[None]),
                      *((k, v) for k, v in loaded.items())]:
        st = location_stats(arr)
        report[name] = {k: v for k, v in st.items() if k not in ("lats", "lons")}
        pk_str = (f"{st['peak_mean_mmh']:.1f}" if len(arr) == 1
                  else f"{st['peak_mean_mmh']:.1f} [{st['peak_min_mmh']:.1f}-{st['peak_max_mmh']:.1f}]")
        print(f"{name:<20} {len(arr):>2} {pk_str:>16} "
              f"({st['centroid_lat']:5.2f}N,{st['centroid_lon']:6.2f}E) "
              f"{st['peak_rms_shift_km']:>11.1f} {st['peak_max_pair_km']:>12.1f} "
              f"{st['area_ge5_px']:>10.1f} {st['area_ge10_px']:>11.1f}")

    # Build 3 x 5 figure if GAN and Diffusion (residual or direct) are present
    diff_key = "diffusion_residual" if "diffusion_residual" in loaded else "diffusion"
    diff_label = "Diffusion (Res.)" if diff_key == "diffusion_residual" else "Diffusion"
    if "unet" in loaded and "gan" in loaded and diff_key in loaded:
        fig, axes = plt.subplots(3, 5, figsize=(13.5, 8.2))
        row1 = [
            ("ERA5 input", era5),
            ("U-Net (MSE)", loaded["unet"][0]),
            ("GAN mean (M=10)", loaded["gan"].mean(0)),
            (f"{diff_label} mean", loaded[diff_key].mean(0)),
            ("PARDIG truth", truth),
        ]
        for c, (title, fld) in enumerate(row1):
            im = plots._show(axes[0, c], fld, title)
            pk, la, lo = _peak_latlon(fld)
            axes[0, c].plot(lo, la, marker="+", color="black", ms=8, mew=1.8)
            axes[0, c].set_xlabel(f"peak {pk:.1f} mm/h", fontsize=8)
        axes[0, 0].set_ylabel("Mean / Single", fontsize=9)

        for r, (label, arr) in enumerate([("GAN", loaded["gan"]), (diff_label, loaded[diff_key])], start=1):
            st = location_stats(arr)
            for c in range(4):
                plots._show(axes[r, c], arr[c], f"{label} m{c + 1}")
                pk, la, lo = _peak_latlon(arr[c])
                axes[r, c].plot(lo, la, marker="+", color="black", ms=8, mew=1.8)
                axes[r, c].set_xlabel(f"peak {pk:.1f} mm/h", fontsize=8)
            spread = arr.std(axis=0)
            im_sp = axes[r, 4].imshow(spread, origin="lower", extent=plots.EXTENT, cmap="magma")
            axes[r, 4].set_xticks([]), axes[r, 4].set_yticks([])
            axes[r, 4].set_title(f"{label} spread (std)", fontsize=9)
            axes[r, 4].set_xlabel(f"peak RMS shift {st['peak_rms_shift_km']:.1f} km", fontsize=8)
            fig.colorbar(im_sp, ax=axes[r, 4], fraction=0.046, pad=0.04, label="mm/h")
            axes[r, 0].set_ylabel(f"{label} samples", fontsize=9)

        fig.suptitle(f"Concrete Event Comparison: {target_time} UTC (+ marks hourly peak location)", fontsize=12)
        fig.subplots_adjust(right=0.90, hspace=0.35, wspace=0.12)
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.72])
        fig.colorbar(im, cax=cax, label="Rainfall (mm/h)")
        out = paths.figures_dir() / "slide_event_walkthrough.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"\nwrote {out}")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--time", default="2023-07-15T00:00", help="UTC hour, e.g. 2023-07-15T00:00")
    p.add_argument("--split", default="test", choices=data.SPLITS)
    a = p.parse_args()
    run(a.time, a.split)


if __name__ == "__main__":
    main()
# done
