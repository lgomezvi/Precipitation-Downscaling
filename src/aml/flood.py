"""T6 Chungcheong flood case study (2023-07-13 to 2023-07-16 UTC). Owner: T6.

Reuses the frozen 2023 test predictions on Drive (zero retraining, zero GPU inference)
and evaluates ERA5, PARDIG, every 10 km downscaling model, and optional native 4 km
radar models against masked 4 km RRBF-KMA radar over Chungcheong.

Key CLAUDE.md contracts respected here:
- All Drive paths come from `aml.paths` and `aml.radar` (no hard-coded Drive paths).
- Never writes to `data/` (owned by T1) and never touches files owned by T1-T5.
- Test data (2023) requires `--allow-test`.
- Do NOT reproject radar: bilinearly interpolate 10 km regular-grid fields
  (`data.GRID_LAT`, `data.GRID_LON`) onto the cropped 4 km Chungcheong radar
  `(lat, lon)` grid (clamping negatives to 0) and score against masked 4 km radar
  using `aml.radar.masked_summary`.

Usage:
    PYTHONPATH=src python -m aml.flood --allow-test
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from aml import data, paths, radar

FLOOD_START = np.datetime64("2023-07-13T00:00", "m")
FLOOD_END = np.datetime64("2023-07-16T23:00", "m")  # inclusive (96 UTC hours)
KEY_FLOOD_HOUR = np.datetime64("2023-07-15T00:00", "m")

# Canonical model ordering & display labels
MODELS_10KM: tuple[tuple[str, str], ...] = (
    ("era5", "ERA5 (10 km bilinear)"),
    ("pardig", "PARDIG (10 km target)"),
    ("unet", "U-Net"),
    ("unet_terrain", "U-Net + terrain"),
    ("gan", "GAN"),
    ("diffusion", "Diffusion (direct)"),
    ("diffusion_residual", "Diffusion (residual)"),
    ("mixed", "Mixed (Diff+GAN)"),
)

MODELS_4KM: tuple[tuple[str, str], ...] = (
    ("radar_bilinear", "ERA5 (4 km native)"),
    ("radar_unet", "Radar U-Net (4 km)"),
    ("radar_diffusion", "Radar Diffusion (4 km)"),
)

RAIN_LEVELS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0]


# ---------------------------------------------------------------------- paths

def metrics_out_path() -> Path:
    return paths.root() / "metrics" / "t6_flood_vs_radar.json"


def panels_figure_path() -> Path:
    return paths.figures_dir() / "t6_flood_panels.png"


def timeseries_figure_path() -> Path:
    return paths.figures_dir() / "t6_flood_timeseries.png"


def summary_figure_path() -> Path:
    return paths.figures_dir() / "t6_flood_vs_radar_summary.png"


def comparison_figure_path() -> Path:
    return paths.figures_dir() / "t6_flood_10km_vs_4km_radar.png"


# ----------------------------------------------------------- alignment & grid

@dataclass(frozen=True)
class FloodAlignment:
    """Strict 1-to-1 UTC timestamp alignment between 10 km test eval and 4 km radar."""

    timestamps: np.ndarray  # (K,) datetime64[m], sorted ascending
    idx_10km_eval: np.ndarray  # (K,) int64 into preds/{model}_test.npy and eidx_10km
    idx_10km_full: np.ndarray  # (K,) int64 into data/{X,Y,t}_test.npy
    idx_radar_full: np.ndarray  # (K,) int64 into radar/splits/{X,Y,M,t}_test.npy
    idx_radar_eval: np.ndarray | None  # (K,) int64 into preds/radar_*_test.npy (or None)


def align_flood_timestamps(
    t_10km_full: np.ndarray,
    eidx_10km: np.ndarray,
    t_radar_full: np.ndarray,
    eidx_radar: np.ndarray | None = None,
    start: np.datetime64 = FLOOD_START,
    end: np.datetime64 = FLOOD_END,
) -> FloodAlignment:
    """Strictly intersect UTC hours in [start, end] between 10 km eval and 4 km radar.

    Guarantees exact timestamp identity across all returned index arrays.
    """
    start_m = np.datetime64(start, "m")
    end_m = np.datetime64(end, "m")

    t10_full = np.asarray(t_10km_full).astype("datetime64[m]")
    eidx10 = np.asarray(eidx_10km, dtype=np.int64)
    t10_eval = t10_full[eidx10]

    tr_full = np.asarray(t_radar_full).astype("datetime64[m]")

    # Map UTC minute timestamp -> index (first occurrence if duplicates ever exist)
    map_10km: dict[np.datetime64, int] = {}
    for eval_pos, ts in enumerate(t10_eval):
        if start_m <= ts <= end_m and ts not in map_10km:
            map_10km[ts] = eval_pos

    map_radar_full: dict[np.datetime64, int] = {}
    for full_pos, ts in enumerate(tr_full):
        if start_m <= ts <= end_m and ts not in map_radar_full:
            map_radar_full[ts] = full_pos

    map_radar_eval: dict[np.datetime64, int] | None = None
    if eidx_radar is not None:
        eidxr = np.asarray(eidx_radar, dtype=np.int64)
        tr_eval = tr_full[eidxr]
        map_radar_eval = {}
        for eval_pos, ts in enumerate(tr_eval):
            if start_m <= ts <= end_m and ts not in map_radar_eval:
                map_radar_eval[ts] = eval_pos

    common_set = set(map_10km.keys()) & set(map_radar_full.keys())
    if map_radar_eval is not None:
        common_set &= set(map_radar_eval.keys())

    if not common_set:
        raise ValueError(
            f"No intersecting UTC timestamps found in [{start_m}, {end_m}] between "
            f"10 km eval ({len(map_10km)} flood hrs) and 4 km radar ({len(map_radar_full)} flood hrs)."
        )

    common_sorted = sorted(common_set)
    ts_arr = np.array(common_sorted, dtype="datetime64[m]")
    idx_10_eval = np.array([map_10km[ts] for ts in common_sorted], dtype=np.int64)
    idx_10_full = eidx10[idx_10_eval]
    idx_r_full = np.array([map_radar_full[ts] for ts in common_sorted], dtype=np.int64)
    idx_r_eval = (
        np.array([map_radar_eval[ts] for ts in common_sorted], dtype=np.int64)
        if map_radar_eval is not None
        else None
    )

    # Defensive verification of exact timestamp identity
    if not (np.array_equal(t10_full[idx_10_full], ts_arr) and np.array_equal(tr_full[idx_r_full], ts_arr)):
        raise AssertionError("Timestamp alignment mismatch after indexing.")

    return FloodAlignment(
        timestamps=ts_arr,
        idx_10km_eval=idx_10_eval,
        idx_10km_full=idx_10_full,
        idx_radar_full=idx_r_full,
        idx_radar_eval=idx_r_eval,
    )


def domain_mask_10km(
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    src_lat: np.ndarray = data.GRID_LAT,
    src_lon: np.ndarray = data.GRID_LON,
) -> np.ndarray:
    """Boolean (H, W) mask of radar pixels lying inside the 10 km regular-grid bounds."""
    lat = np.asarray(src_lat, dtype=np.float64)
    lon = np.asarray(src_lon, dtype=np.float64)
    tlat = np.asarray(target_lat, dtype=np.float64)
    tlon = np.asarray(target_lon, dtype=np.float64)
    return (
        (tlat >= float(lat.min()))
        & (tlat <= float(lat.max()))
        & (tlon >= float(lon.min()))
        & (tlon <= float(lon.max()))
    )


def interpolate_10km_to_radar(
    field_10km: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    src_lat: np.ndarray = data.GRID_LAT,
    src_lon: np.ndarray = data.GRID_LON,
    chunk: int = 32,
) -> np.ndarray:
    """Bilinearly interpolate 10 km regular-grid fields onto 2D radar (lat, lon) grid.

    Never reprojects radar. Accepts (N, H10, W10) or (N, M, H10, W10) in mm/h,
    returns float32 of shape (N, H, W) or (N, M, H, W) with negatives clamped to 0
    and any out-of-domain pixels set to 0.0 (excluded separately via `domain_mask_10km`).
    """
    arr = np.asarray(field_10km, dtype=np.float32)
    if arr.ndim not in (3, 4):
        raise ValueError(f"expected 3D (N,H,W) or 4D (N,M,H,W) array, got {arr.shape}")

    lat = np.asarray(src_lat, dtype=np.float64)
    lon = np.asarray(src_lon, dtype=np.float64)
    tlat = np.asarray(target_lat, dtype=np.float64)
    tlon = np.asarray(target_lon, dtype=np.float64)

    if arr.shape[-2:] != (len(lat), len(lon)):
        raise ValueError(
            f"10 km field spatial shape {arr.shape[-2:]} != ({len(lat)}, {len(lon)})"
        )
    if tlat.ndim != 2 or tlat.shape != tlon.shape:
        raise ValueError(f"target lat/lon must be matching 2D grids, got {tlat.shape}, {tlon.shape}")

    was_3d = arr.ndim == 3
    lead_shape = arr.shape[:-2]
    flat = arr.reshape(-1, len(lat), len(lon))

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        flat = flat[:, ::-1, :]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        flat = flat[:, :, ::-1]

    n_total = flat.shape[0]
    h_out, w_out = tlat.shape
    out = np.empty((n_total, h_out, w_out), dtype=np.float32)
    if n_total == 0:
        return out.reshape(lead_shape + (h_out, w_out))

    pts = np.stack([tlat, tlon], axis=-1)  # (H, W, 2)
    for i in range(0, n_total, chunk):
        sub = flat[i : i + chunk]  # (B, H10, W10)
        vals = np.moveaxis(sub, 0, -1)  # (H10, W10, B)
        interp = RegularGridInterpolator(
            (lat, lon), vals, method="linear", bounds_error=False, fill_value=np.nan
        )
        res = interp(pts)  # (H, W, B)
        res = np.moveaxis(res, -1, 0).astype(np.float32)
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        out[i : i + chunk] = np.clip(res, 0.0, None)

    return out.reshape(lead_shape + (h_out, w_out))


# ----------------------------------------------------------- metrics & stats

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            cwd=paths.REPO,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _json_clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_json_clean(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return x


def radar_truth_stats(truth: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Summary distribution stats for masked 4 km radar truth over the flood window."""
    y = np.asarray(truth, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    wet_hrs = radar.is_wet_masked(y, m)
    valid = y[m]
    if valid.size == 0:
        return {
            "n_hours": int(len(y)),
            "n_wet_hours": int(wet_hrs.sum()),
            "n_valid_pixels": 0,
            "valid_pixel_frac": 0.0,
            "mean_mmh": None,
            "p95_mmh": None,
            "p99_mmh": None,
            "peak_mmh": None,
            "frac_gt_10": None,
            "frac_gt_50": None,
            "frac_gt_75": None,
            "n_pixels_gt_75": 0,
        }
    return {
        "n_hours": int(len(y)),
        "n_wet_hours": int(wet_hrs.sum()),
        "n_valid_pixels": int(valid.size),
        "valid_pixel_frac": round(float(m.mean()), 4),
        "mean_mmh": float(valid.mean(dtype=np.float64)),
        "p95_mmh": float(np.percentile(valid, 95)),
        "p99_mmh": float(np.percentile(valid, 99)),
        "peak_mmh": float(valid.max()),
        "frac_gt_10": float((valid >= 10.0).mean()),
        "frac_gt_50": float((valid >= 50.0).mean()),
        "frac_gt_75": float((valid > data.MAX_MMH).mean()),
        "n_pixels_gt_75": int((valid > data.MAX_MMH).sum()),
    }


def score_against_radar(
    pred_4km: np.ndarray,
    radar_y: np.ndarray,
    mask: np.ndarray,
    label: str,
    grid_group: str,
) -> dict[str, Any]:
    """Score (N, M, H, W) mm/h predictions on 4 km grid against masked 4 km radar.

    Uses `aml.radar.masked_summary` for RMSE, MAE, Bias, CRPS, CSI@1/5/10, and adds
    unbiased peak/p99 rainfall stats to highlight PARDIG's 75 mm/h cap and U-Net blur:
    - `p99_mmh`: 99th percentile pooled over valid pixels & members (equals field p99 for M=1).
    - `peak_mmh`: mean across members of each member's event-wide valid-pixel maximum
      (unbiased wrt ensemble size M; equals field max for M=1).
    - `ens_mean_p99_mmh` / `ens_mean_peak_mmh`: tail stats of the ensemble mean.
    """
    p = np.clip(np.asarray(pred_4km, dtype=np.float32), 0.0, None)
    y = np.asarray(radar_y, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if p.ndim == 3:
        p = p[:, None, :, :]

    n_hrs, n_mem = int(p.shape[0]), int(p.shape[1])
    metrics_all = radar.masked_summary(p, y, m)

    wet_hrs = radar.is_wet_masked(y, m)
    metrics_wet = (
        radar.masked_summary(p[wet_hrs], y[wet_hrs], m[wet_hrs]) if wet_hrs.any() else None
    )

    pmean = p.mean(axis=1)
    if m.any():
        pmean_valid = pmean[m]
        ens_mean_p99 = float(np.percentile(pmean_valid, 99))
        ens_mean_peak = float(pmean_valid.max())
        mean_mmh = float(pmean_valid.mean(dtype=np.float64))

        # Per-member distribution stats (unbiased with respect to M)
        mem_peaks = np.array([float(p[:, j][m].max()) for j in range(n_mem)], dtype=np.float64)
        mem_p95s = np.array([float(np.percentile(p[:, j][m], 95)) for j in range(n_mem)], dtype=np.float64)
        mem_p99s = np.array([float(np.percentile(p[:, j][m], 99)) for j in range(n_mem)], dtype=np.float64)
        frac_10 = float(np.mean([(p[:, j][m] >= 10.0).mean() for j in range(n_mem)]))
        frac_50 = float(np.mean([(p[:, j][m] >= 50.0).mean() for j in range(n_mem)]))
        frac_75 = float(np.mean([(p[:, j][m] > data.MAX_MMH).mean() for j in range(n_mem)]))

        peak_mmh = float(mem_peaks.mean())
        member_peak_max = float(mem_peaks.max())
        p95_mmh = float(mem_p95s.mean())
        p99_mmh = float(mem_p99s.mean())

        if n_mem > 1:
            spread = p.std(axis=1)
            mean_spread = float(spread[m].mean(dtype=np.float64))
            wet_px = m & (y >= data.WET_THRESH)
            wet_spread = float(spread[wet_px].mean(dtype=np.float64)) if wet_px.any() else 0.0
        else:
            mean_spread = 0.0
            wet_spread = 0.0
    else:
        mean_mmh = p95_mmh = p99_mmh = peak_mmh = member_peak_max = float("nan")
        ens_mean_p99 = ens_mean_peak = frac_10 = frac_50 = frac_75 = float("nan")
        mean_spread = wet_spread = float("nan")

    return _json_clean({
        "label": label,
        "grid_group": grid_group,
        "n_hours": n_hrs,
        "n_members": n_mem,
        "all": metrics_all,
        "wet": metrics_wet,
        "extremes": {
            "mean_mmh": mean_mmh,
            "p95_mmh": p95_mmh,
            "p99_mmh": p99_mmh,
            "peak_mmh": peak_mmh,
            "member_peak_max_mmh": member_peak_max,
            "ens_mean_p99_mmh": ens_mean_p99,
            "ens_mean_peak_mmh": ens_mean_peak,
            "frac_gt_10": frac_10,
            "frac_gt_50": frac_50,
            "frac_gt_75": frac_75,
            "mean_spread_mmh": mean_spread,
            "wet_spread_mmh": wet_spread,
        },
    })


def compute_hourly_series(pred_4km: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Compute hourly Chungcheong valid-pixel domain mean & peak (with member spread bands).

    pred_4km: (N, M, H, W) or (N, H, W) float32 mm/h
    mask:     (N, H, W) bool
    Returns dict of 1D float32 arrays of length N.
    """
    p = np.clip(np.asarray(pred_4km, dtype=np.float32), 0.0, None)
    if p.ndim == 3:
        p = p[:, None, :, :]
    m = np.asarray(mask, dtype=bool)
    n, n_mem = p.shape[0], p.shape[1]

    mean_ens = np.zeros(n, dtype=np.float32)
    mean_std = np.zeros(n, dtype=np.float32)
    mean_lo = np.zeros(n, dtype=np.float32)
    mean_hi = np.zeros(n, dtype=np.float32)

    peak_ens_mean = np.zeros(n, dtype=np.float32)
    peak_mem_mean = np.zeros(n, dtype=np.float32)
    peak_mem_lo = np.zeros(n, dtype=np.float32)
    peak_mem_hi = np.zeros(n, dtype=np.float32)
    pixel_spread_mean = np.zeros(n, dtype=np.float32)

    for i in range(n):
        mi = m[i]
        if not mi.any():
            continue
        pi = p[i]  # (M, H, W)
        mem_means = np.array([pi[j][mi].mean(dtype=np.float64) for j in range(n_mem)], dtype=np.float64)
        mem_peaks = np.array([pi[j][mi].max() for j in range(n_mem)], dtype=np.float64)

        mean_ens[i] = float(mem_means.mean())
        mean_std[i] = float(mem_means.std()) if n_mem > 1 else 0.0
        mean_lo[i] = float(mem_means.min())
        mean_hi[i] = float(mem_means.max())

        peak_ens_mean[i] = float(pi.mean(axis=0)[mi].max())
        peak_mem_mean[i] = float(mem_peaks.mean())
        peak_mem_lo[i] = float(mem_peaks.min())
        peak_mem_hi[i] = float(mem_peaks.max())
        pixel_spread_mean[i] = float(pi.std(axis=0)[mi].mean(dtype=np.float64)) if n_mem > 1 else 0.0

    return {
        "domain_mean": mean_ens,
        "domain_mean_std": mean_std,
        "domain_mean_min": mean_lo,
        "domain_mean_max": mean_hi,
        "peak_ens_mean": peak_ens_mean,
        "peak_member_mean": peak_mem_mean,
        "peak_member_min": peak_mem_lo,
        "peak_member_max": peak_mem_hi,
        "pixel_spread_mean": pixel_spread_mean,
    }


def select_peak_hours(
    timestamps: np.ndarray,
    radar_hourly_mean: np.ndarray,
    n_hours: int = 5,
    anchor_time: np.datetime64 = KEY_FLOOD_HOUR,
    min_gap_hours: int = 4,
) -> np.ndarray:
    """Select `n_hours` peak flood row indices chronologically, always including anchor_time.

    Uses greedy spacing (`min_gap_hours`) so panel rows capture distinct storm pulses across
    July 13-16 instead of 5 adjacent hours, while degrading smoothly on small sequences.
    """
    n = len(timestamps)
    k = min(max(1, int(n_hours)), n)
    if k == n:
        return np.arange(n, dtype=np.int64)

    ts_m = np.asarray(timestamps).astype("datetime64[m]")
    anchor_m = np.datetime64(anchor_time, "m")
    scores = np.asarray(radar_hourly_mean, dtype=np.float64)
    gap = min_gap_hours if n >= 24 else 1

    picked: list[int] = []
    anchor_hits = np.flatnonzero(ts_m == anchor_m)
    if len(anchor_hits):
        picked.append(int(anchor_hits[0]))

    order = np.argsort(scores)[::-1]
    for cur_gap in (gap, max(1, gap // 2), 0):
        for idx in order:
            idx_i = int(idx)
            if idx_i in picked:
                continue
            if cur_gap > 0 and any(
                abs(int((ts_m[idx_i] - ts_m[p]) / np.timedelta64(1, "h"))) < cur_gap
                for p in picked
            ):
                continue
            picked.append(idx_i)
            if len(picked) == k:
                break
        if len(picked) == k:
            break

    return np.array(sorted(picked[:k]), dtype=np.int64)


# ----------------------------------------------------------- markdown report

def _fmt(v: float | None, spec: str = ".4f") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return format(v, spec)


def format_markdown_table(report: dict[str, Any]) -> str:
    """Render a clean slide/README-ready Markdown table from the T6 metrics report."""
    meta = report["event"]
    truth = report["radar_truth"]
    lines: list[str] = [
        f"### T6 Chungcheong Flood vs 4 km RRBF-KMA Radar "
        f"({meta['first_utc']} to {meta['last_utc']} UTC, {meta['n_hours']} h, "
        f"{100.0 * truth['valid_pixel_frac']:.1f}% valid pixels)",
        "",
        "#### 10 km Models & PARDIG (bilinearly interpolated to 4 km Chungcheong radar grid)",
        "",
        "| Model | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | CSI@5 | CSI@10 | p99 (mm/h) | Peak (mm/h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **RRBF-KMA Radar (4 km truth)** | — | — | — | — | — | — | — | — | "
            f"**{_fmt(truth['p99_mmh'], '.2f')}** | **{_fmt(truth['peak_mmh'], '.1f')}** |"
        ),
    ]

    def _row(entry: dict[str, Any]) -> str:
        a = entry["all"]
        ex = entry["extremes"]
        return (
            f"| {entry['label']} | {entry['n_members']} | "
            f"{_fmt(a['rmse'])} | {_fmt(a['mae'])} | {_fmt(a['bias'], '+.4f')} | "
            f"**{_fmt(a['crps'])}** | {_fmt(a['csi_1'])} | {_fmt(a['csi_5'])} | {_fmt(a['csi_10'])} | "
            f"{_fmt(ex['p99_mmh'], '.2f')} | {_fmt(ex['peak_mmh'], '.1f')} |"
        )

    for key, _ in MODELS_10KM:
        if key in report["models_10km"]:
            lines.append(_row(report["models_10km"][key]))

    if report["models_4km"]:
        lines.extend([
            "",
            "#### Native 4 km Radar-Trained Models (same flood hours & Chungcheong mask)",
            "",
            "| Model | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | CSI@5 | CSI@10 | p99 (mm/h) | Peak (mm/h) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for key, _ in MODELS_4KM:
            if key in report["models_4km"]:
                lines.append(_row(report["models_4km"][key]))

    lines.extend([
        "",
        "_Notes: p99 and Peak for ensemble models (M>1) are averaged across individual members "
        "(unbiased wrt M) to preserve sharp convective peaks; RMSE/MAE/Bias/CSI use ensemble mean._",
    ])
    return "\n".join(lines)


# ------------------------------------------------------------------- figures

def _rain_cmap_norm():
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    cmap = plt.get_cmap("turbo").with_extremes(under="white", bad="#d9d9d9")
    norm = BoundaryNorm(RAIN_LEVELS, cmap.N, extend="both")
    return cmap, norm


def _spread_cmap():
    import matplotlib.pyplot as plt

    return plt.get_cmap("YlOrRd").with_extremes(under="white", bad="#d9d9d9")


def plot_flood_panels(
    fields_by_col: list[tuple[str, np.ndarray, bool]],
    mask: np.ndarray,
    timestamps: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    row_indices: np.ndarray,
    out_path: Path | None = None,
    primary_diff_label: str = "Diffusion (Res.)",
) -> Path:
    """Save T6 multi-hour Chungcheong panel comparison figure.

    fields_by_col: list of (column_title, array (N, H, W), is_spread_bool)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nrows = len(row_indices)
    ncols = len(fields_by_col)
    rain_cmap, rain_norm = _rain_cmap_norm()
    spread_cmap = _spread_cmap()

    # Unified sequential scale for the Diffusion spread column across selected rows
    spread_vals = [
        arr[r][mask[r]]
        for _, arr, is_sp in fields_by_col
        if is_sp
        for r in row_indices
        if mask[r].any()
    ]
    if spread_vals:
        all_sp = np.concatenate(spread_vals)
        spread_vmax = max(2.0, float(np.percentile(all_sp, 99.5)))
    else:
        spread_vmax = 5.0

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.35 * ncols + 0.6, 2.35 * nrows + 1.25),
        squeeze=False,
        gridspec_kw={"wspace": 0.06, "hspace": 0.10},
    )

    last_rain_im = None
    last_spread_im = None
    ts_m = np.asarray(timestamps).astype("datetime64[m]")
    lon_span = float(lon.max() - lon.min())
    lat_span = float(lat.max() - lat.min())
    lon_ticks = np.linspace(float(lon.min()) + 0.16 * lon_span, float(lon.max()) - 0.16 * lon_span, 3)
    lat_ticks = np.linspace(float(lat.min()) + 0.12 * lat_span, float(lat.max()) - 0.12 * lat_span, 3)

    for r_i, idx in enumerate(row_indices):
        mi = mask[idx]
        t_str = str(ts_m[idx])[:16].replace("T", "\n")
        if ts_m[idx] == KEY_FLOOD_HOUR:
            t_str += " UTC *"
        else:
            t_str += " UTC"

        for c_i, (title, arr, is_spread) in enumerate(fields_by_col):
            ax = axes[r_i, c_i]
            raw = np.asarray(arr[idx], dtype=np.float32)
            shown = np.where(mi, raw, np.nan)

            if is_spread:
                im = ax.pcolormesh(
                    lon, lat, shown, shading="auto", cmap=spread_cmap, vmin=0.0, vmax=spread_vmax
                )
                last_spread_im = im
            else:
                im = ax.pcolormesh(
                    lon, lat, shown, shading="auto", cmap=rain_cmap, norm=rain_norm
                )
                last_rain_im = im

            if (
                float(lon.min()) <= radar.CENTER_LON <= float(lon.max())
                and float(lat.min()) <= radar.CENTER_LAT <= float(lat.max())
            ):
                ax.plot(radar.CENTER_LON, radar.CENTER_LAT, "k+", ms=6, mew=1.2, alpha=0.75)

            if mi.any():
                vmax_tile = float(raw[mi].max())
                badge = f"max {vmax_tile:.1f}"
                ax.text(
                    0.97, 0.96, badge,
                    transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.0, fontweight="bold",
                    color="#111111",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.80, "lw": 0.4},
                )

            if r_i == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5)
            if c_i == 0:
                ax.set_ylabel(t_str, fontsize=8.0, fontweight="bold")
                ax.set_yticks(lat_ticks)
                ax.set_yticklabels([f"{v:.1f}N" for v in lat_ticks], fontsize=6.5)
            else:
                ax.set_yticks([])

            if r_i == nrows - 1:
                ax.set_xticks(lon_ticks)
                ax.set_xticklabels([f"{v:.1f}E" for v in lon_ticks], fontsize=6.5)
            else:
                ax.set_xticks([])

    # Dedicated colorbars: rainfall (left-center) and diffusion spread (right)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.11)
    if last_rain_im is not None:
        cax_rain = fig.add_axes([0.08, 0.042, 0.56, 0.020])
        cb_r = fig.colorbar(last_rain_im, cax=cax_rain, orientation="horizontal")
        cb_r.set_label("Rainfall rate (mm/h)", fontsize=8.5)
        cb_r.set_ticks(RAIN_LEVELS)
        cb_r.set_ticklabels([f"{v:g}" for v in RAIN_LEVELS])
        cb_r.ax.tick_params(labelsize=7.5)
    if last_spread_im is not None:
        cax_sp = fig.add_axes([0.70, 0.042, 0.25, 0.020])
        cb_s = fig.colorbar(last_spread_im, cax=cax_sp, orientation="horizontal")
        cb_s.set_label(f"{primary_diff_label} spread (std, mm/h)", fontsize=8.5)
        cb_s.ax.tick_params(labelsize=7.5)

    fig.suptitle(
        "Chungcheong Flood Case Study (Jul 13–16, 2023) — 10 km Models vs PARDIG & 4 km RRBF-KMA Radar "
        "(* = 2023-07-15 00Z peak; + = 36.5N, 127.5E)",
        fontsize=11.0,
        fontweight="bold",
        y=0.965,
    )

    out = Path(out_path) if out_path is not None else panels_figure_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_flood_timeseries(
    timestamps: np.ndarray,
    radar_series: dict[str, np.ndarray],
    model_series: dict[str, dict[str, np.ndarray]],
    selected_rows: np.ndarray,
    primary_diff_key: str = "diffusion_residual",
    out_path: Path | None = None,
) -> Path:
    """Save 2-panel Chungcheong 96-hour rainfall timeseries (domain mean + hourly peak)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    t_plot = np.asarray(timestamps, dtype="datetime64[m]").astype("datetime64[s]").tolist()
    fig, (ax_mean, ax_peak) = plt.subplots(
        2, 1, figsize=(12.2, 6.8), sharex=True, constrained_layout=True
    )

    style_map = {
        "era5": ("ERA5 (10 km bilinear)", "#7f7f7f", ":", 1.4),
        "pardig": ("PARDIG (10 km target)", "#7b2cbf", "--", 1.7),
        "unet": ("U-Net (10 km)", "#1f77b4", "-", 1.5),
        "gan": ("GAN", "#ff7f0e", "-", 1.5),
        "diffusion_residual": ("Diffusion (Res.)", "#d62728", "-", 2.0),
        "diffusion": ("Diffusion (Direct)", "#d62728", "-", 2.0),
        "radar_diffusion": ("Radar Diffusion (4 km)", "#2ca02c", "-.", 1.6),
    }

    plot_order = ["era5", "pardig", "unet", "gan", primary_diff_key]
    if "radar_diffusion" in model_series:
        plot_order.append("radar_diffusion")

    # Mark selected peak hours vertically
    for idx in selected_rows:
        is_key = np.asarray(timestamps)[idx].astype("datetime64[m]") == KEY_FLOOD_HOUR
        kw = {"color": "#b00020", "ls": "--", "lw": 1.1, "alpha": 0.55} if is_key else {
            "color": "#bbbbbb", "ls": ":", "lw": 0.9, "alpha": 0.7
        }
        ax_mean.axvline(t_plot[idx], **kw)
        ax_peak.axvline(t_plot[idx], **kw)

    # Radar truth first (bold black)
    ax_mean.plot(
        t_plot, radar_series["domain_mean"], color="black", lw=2.3, label="RRBF-KMA Radar (4 km truth)", zorder=6
    )
    ax_peak.plot(
        t_plot, radar_series["peak_ens_mean"], color="black", lw=2.3, label="RRBF-KMA Radar (4 km truth)", zorder=6
    )

    for key in plot_order:
        if key not in model_series:
            continue
        ser = model_series[key]
        label, color, ls, lw = style_map.get(key, (key, "#444444", "-", 1.4))
        is_primary_diff = key == primary_diff_key

        ax_mean.plot(t_plot, ser["domain_mean"], color=color, ls=ls, lw=lw, label=label, zorder=5 if is_primary_diff else 4)
        ax_peak.plot(
            t_plot, ser["peak_member_mean"], color=color, ls=ls, lw=lw,
            label=label if is_primary_diff else label,
            zorder=5 if is_primary_diff else 4,
        )

        if is_primary_diff:
            # Spread band on domain mean: member min-max + mean +/- 1 sigma of pixelwise spread?
            # Use exact member min-max envelope (and +/- 1 std of member means if distinct)
            lo_m = ser["domain_mean_min"]
            hi_m = ser["domain_mean_max"]
            ax_mean.fill_between(
                t_plot, lo_m, hi_m, color=color, alpha=0.20,
                label=f"{label} member range", zorder=3,
            )
            ax_peak.fill_between(
                t_plot, ser["peak_member_min"], ser["peak_member_max"],
                color=color, alpha=0.18,
                label=f"{label} member peak range", zorder=3,
            )

    # Highlight PARDIG 75 mm/h cap on the peak panel
    ax_peak.axhline(
        data.MAX_MMH, color="#7b2cbf", ls=":", lw=1.4, alpha=0.85,
        label=f"PARDIG cap ({int(data.MAX_MMH)} mm/h)",
    )

    ax_mean.set_ylabel("Domain-mean rain (mm/h)", fontsize=9.5, fontweight="bold")
    ax_mean.set_title(
        "Hourly Chungcheong Domain-Mean & Peak Rainfall (Jul 13–16, 2023 UTC; dashed red = 2023-07-15 00Z)",
        fontsize=11.0,
        fontweight="bold",
    )
    ax_mean.grid(True, alpha=0.28)
    ax_mean.set_ylim(bottom=0.0)
    ax_mean.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.9)

    ax_peak.set_ylabel("Hourly peak pixel (mm/h)", fontsize=9.5, fontweight="bold")
    ax_peak.set_xlabel("Time (UTC)", fontsize=9.5, fontweight="bold")
    ax_peak.grid(True, alpha=0.28)
    ax_peak.set_ylim(bottom=0.0)
    ax_peak.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.9)

    span_h = (
        int((timestamps[-1] - timestamps[0]) / np.timedelta64(1, "h")) if len(timestamps) > 1 else 0
    )
    if span_h >= 24:
        ax_peak.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%HZ"))
        ax_peak.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    else:
        ax_peak.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
        ax_peak.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_peak.tick_params(axis="x", labelsize=8.5)

    out = Path(out_path) if out_path is not None else timeseries_figure_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_flood_summary(
    report: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """Save clean slide-ready 3-panel summary visual scoring every model vs 4 km Radar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries_10: list[tuple[str, dict[str, Any]]] = [
        (k, report["models_10km"][k]) for k, _ in MODELS_10KM if k in report["models_10km"]
    ]
    entries_4: list[tuple[str, dict[str, Any]]] = [
        (k, report["models_4km"][k]) for k, _ in MODELS_4KM if k in report["models_4km"]
    ]

    all_entries = entries_10 + entries_4
    n_10 = len(entries_10)
    n_tot = len(all_entries)
    if n_tot == 0:
        raise ValueError("No scored models found in report to plot summary.")

    # Vertical positions (top to bottom) with a clean visual gap between 10 km and 4 km groups
    y_pos = []
    cur_y = 0.0
    for i in range(n_tot):
        if n_10 > 0 and i == n_10 and entries_4:
            cur_y += 0.65
        y_pos.append(cur_y)
        cur_y += 1.0
    y_pos = np.array(y_pos, dtype=float)
    sep_y = (y_pos[n_10 - 1] + y_pos[n_10]) / 2.0 if (n_10 > 0 and entries_4) else None

    def _val(v: float | None) -> float:
        return 0.0 if v is None else float(v)

    labels = [e["label"] for _, e in all_entries]
    crps = np.array([_val(e["all"]["crps"]) for _, e in all_entries], dtype=float)
    rmse = np.array([_val(e["all"]["rmse"]) for _, e in all_entries], dtype=float)
    csi5_raw = [e["all"]["csi_5"] for _, e in all_entries]
    csi10_raw = [e["all"]["csi_10"] for _, e in all_entries]
    csi5 = np.array([_val(v) for v in csi5_raw], dtype=float)
    csi10 = np.array([_val(v) for v in csi10_raw], dtype=float)
    peak = np.array([_val(e["extremes"]["peak_mmh"]) for _, e in all_entries], dtype=float)
    p99 = np.array([_val(e["extremes"]["p99_mmh"]) for _, e in all_entries], dtype=float)

    truth_peak = _val(report["radar_truth"]["peak_mmh"])
    truth_p99 = _val(report["radar_truth"]["p99_mmh"])

    def _bar_color(key: str) -> str:
        if key in ("era5", "radar_bilinear"):
            return "#8c8c8c"
        if key == "pardig":
            return "#7b2cbf"
        if key in ("unet", "unet_terrain", "radar_unet"):
            return "#2b6cb0"
        if key == "gan":
            return "#e67e22"
        if key in ("diffusion", "diffusion_residual"):
            return "#c0392b"
        if key == "mixed":
            return "#8e44ad"
        if key == "radar_diffusion":
            return "#1e8449"
        return "#4a5568"

    colors = [_bar_color(k) for k, _ in all_entries]

    fig, axes = plt.subplots(
        1, 3, figsize=(15.2, max(4.8, 0.50 * n_tot + 1.8)), sharey=True, constrained_layout=True
    )

    # Panel A: CRPS vs 4 km Radar (lower is better), with RMSE annotated
    ax0 = axes[0]
    ax0.barh(y_pos, crps, height=0.62, color=colors, alpha=0.92, edgecolor="white")
    x0_max = max(0.5, float(crps.max()) * 1.38)
    for y_i, c_v, r_v in zip(y_pos, crps, rmse):
        ax0.text(c_v + x0_max * 0.015, y_i, f"{c_v:.3f} (RMSE {r_v:.2f})", va="center", fontsize=8.0)
    ax0.set_xlim(0.0, x0_max)
    ax0.set_xlabel("CRPS vs 4 km Radar (mm/h, lower is better)", fontsize=9.0, fontweight="bold")
    ax0.set_title("A. Probabilistic Error (CRPS & RMSE)", fontsize=10.0, fontweight="bold")
    ax0.grid(axis="x", alpha=0.28)

    # Panel B: Heavy-Rain CSI@5 & CSI@10 (higher is better)
    ax1 = axes[1]
    h = 0.34
    ax1.barh(y_pos - h / 2, csi5, height=h, color="#2b6cb0", alpha=0.88, label="CSI ≥ 5 mm/h")
    ax1.barh(y_pos + h / 2, csi10, height=h, color="#d62728", alpha=0.88, label="CSI ≥ 10 mm/h")
    x1_max = max(0.15, float(max(csi5.max(), csi10.max())) * 1.32)
    for y_i, v5, v10, r5, r10 in zip(y_pos, csi5, csi10, csi5_raw, csi10_raw):
        t5 = "—" if r5 is None else f"{v5:.3f}"
        t10 = "—" if r10 is None else f"{v10:.3f}"
        ax1.text(v5 + x1_max * 0.015, y_i - h / 2, t5, va="center", fontsize=7.2, color="#1a365d")
        ax1.text(v10 + x1_max * 0.015, y_i + h / 2, t10, va="center", fontsize=7.2, color="#742a2a")
    ax1.set_xlim(0.0, x1_max)
    ax1.set_xlabel("Critical Success Index (higher is better)", fontsize=9.0, fontweight="bold")
    ax1.set_title("B. Heavy-Rain Detection (CSI@5 & CSI@10)", fontsize=10.0, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2, frameon=True)
    ax1.grid(axis="x", alpha=0.28)

    # Panel C: Extreme Fidelity — Event Peak & p99 vs Radar Truth
    ax2 = axes[2]
    ax2.barh(y_pos, peak, height=0.62, color=colors, alpha=0.85, edgecolor="white")
    if truth_peak > 0:
        ax2.axvline(truth_peak, color="black", ls="--", lw=1.8, label=f"Radar peak ({truth_peak:.1f})")
    ax2.axvline(data.MAX_MMH, color="#7b2cbf", ls=":", lw=1.5, label=f"PARDIG cap ({int(data.MAX_MMH)})")
    x2_max = max(truth_peak, float(peak.max()), data.MAX_MMH) * 1.38
    for y_i, pk, q99 in zip(y_pos, peak, p99):
        ax2.text(pk + x2_max * 0.015, y_i, f"{pk:.1f} (p99 {q99:.1f})", va="center", fontsize=8.0)
    ax2.set_xlim(0.0, x2_max)
    ax2.set_xlabel("Event Peak mm/h (member mean; p99 in parens)", fontsize=9.0, fontweight="bold")
    ax2.set_title(f"C. Extremes vs Radar (truth p99 = {truth_p99:.1f} mm/h)", fontsize=10.0, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2, frameon=True)
    ax2.grid(axis="x", alpha=0.28)

    # Group separator line & labels
    if sep_y is not None:
        for ax in axes:
            ax.axhline(sep_y, color="#333333", ls="--", lw=0.9, alpha=0.6)
        ax0.text(x0_max * 0.98, sep_y - 0.14, "▲ 10 km → 4 km", ha="right", va="bottom", fontsize=7.5, color="#333333")
        ax0.text(x0_max * 0.98, sep_y + 0.14, "▼ Native 4 km", ha="right", va="top", fontsize=7.5, color="#1e8449")

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax0.invert_yaxis()

    meta = report["event"]
    fig.suptitle(
        f"T6 Chungcheong Flood Summary ({meta['first_utc']} to {meta['last_utc']} UTC, "
        f"{meta['n_hours']} h) — Every Model Scored vs 4 km RRBF-KMA Radar",
        fontsize=11.5,
        fontweight="bold",
    )

    out = Path(out_path) if out_path is not None else summary_figure_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_10km_vs_4km_companion(
    era5_4km: np.ndarray,
    diff10_4km: np.ndarray,
    radar_diff_4km: np.ndarray,
    radar_y: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    row_indices: np.ndarray,
    primary_diff_label: str = "10 km Diff (Res.)",
    out_path: Path | None = None,
) -> Path:
    """Save companion figure comparing 10 km residual diffusion vs 4 km radar diffusion vs 4 km Radar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [
        ("ERA5\n(4 km)", era5_4km[:, 0] if era5_4km.ndim == 4 else era5_4km),
        (f"{primary_diff_label}\nmean", diff10_4km.mean(axis=1)),
        (f"{primary_diff_label}\nmember 1", diff10_4km[:, 0]),
        ("4 km Radar Diff\nmean", radar_diff_4km.mean(axis=1)),
        ("4 km Radar Diff\nmember 1", radar_diff_4km[:, 0]),
        ("RRBF-KMA Radar\n(4 km truth)", radar_y),
    ]
    nrows = len(row_indices)
    ncols = len(cols)
    rain_cmap, rain_norm = _rain_cmap_norm()
    ts_m = np.asarray(timestamps).astype("datetime64[m]")
    lon_span = float(lon.max() - lon.min())
    lat_span = float(lat.max() - lat.min())
    lon_ticks = np.linspace(float(lon.min()) + 0.16 * lon_span, float(lon.max()) - 0.16 * lon_span, 3)
    lat_ticks = np.linspace(float(lat.min()) + 0.12 * lat_span, float(lat.max()) - 0.12 * lat_span, 3)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.45 * ncols + 0.5, 2.35 * nrows + 1.25),
        squeeze=False,
        gridspec_kw={"wspace": 0.06, "hspace": 0.10},
    )

    last_im = None
    for r_i, idx in enumerate(row_indices):
        mi = mask[idx]
        t_str = str(ts_m[idx])[:16].replace("T", "\n") + (" UTC *" if ts_m[idx] == KEY_FLOOD_HOUR else " UTC")
        for c_i, (title, arr) in enumerate(cols):
            ax = axes[r_i, c_i]
            raw = np.asarray(arr[idx], dtype=np.float32)
            shown = np.where(mi, raw, np.nan)
            last_im = ax.pcolormesh(lon, lat, shown, shading="auto", cmap=rain_cmap, norm=rain_norm)
            if (
                float(lon.min()) <= radar.CENTER_LON <= float(lon.max())
                and float(lat.min()) <= radar.CENTER_LAT <= float(lat.max())
            ):
                ax.plot(radar.CENTER_LON, radar.CENTER_LAT, "k+", ms=6, mew=1.2, alpha=0.75)

            if mi.any():
                ax.text(
                    0.97, 0.96, f"max {float(raw[mi].max()):.1f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold",
                    color="#111111",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.80, "lw": 0.4},
                )
            if r_i == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5)
            if c_i == 0:
                ax.set_ylabel(t_str, fontsize=8.0, fontweight="bold")
                ax.set_yticks(lat_ticks)
                ax.set_yticklabels([f"{v:.1f}N" for v in lat_ticks], fontsize=6.5)
            else:
                ax.set_yticks([])
            if r_i == nrows - 1:
                ax.set_xticks(lon_ticks)
                ax.set_xticklabels([f"{v:.1f}E" for v in lon_ticks], fontsize=6.5)
            else:
                ax.set_xticks([])

    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.11)
    if last_im is not None:
        cax = fig.add_axes([0.18, 0.042, 0.64, 0.020])
        cb = fig.colorbar(last_im, cax=cax, orientation="horizontal")
        cb.set_label("Rainfall rate (mm/h)", fontsize=8.5)
        cb.set_ticks(RAIN_LEVELS)
        cb.set_ticklabels([f"{v:g}" for v in RAIN_LEVELS])
        cb.ax.tick_params(labelsize=7.5)

    fig.suptitle(
        "10 km PARDIG-Trained Diffusion vs Native 4 km Radar-Trained Diffusion (Jul 13–16, 2023 Chungcheong Flood)",
        fontsize=11.0,
        fontweight="bold",
        y=0.965,
    )

    out = Path(out_path) if out_path is not None else comparison_figure_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ----------------------------------------------------------- main orchestrator

def _load_10km_pred_flood(
    model_key: str,
    idx_10km_eval: np.ndarray,
    idx_10km_full: np.ndarray,
    X_10km: np.ndarray,
    Y_10km: np.ndarray,
) -> np.ndarray | None:
    """Load (K, M, 64, 64) float32 mm/h predictions for the flood hours, or None if missing."""
    if model_key == "pardig":
        return np.clip(np.asarray(Y_10km[idx_10km_full], dtype=np.float32), 0.0, None)[:, None]
    if model_key == "era5":
        bp = paths.preds_path("bilinear", "test")
        if bp.exists():
            arr = np.load(bp, mmap_mode="r")
            return np.clip(np.asarray(arr[idx_10km_eval], dtype=np.float32), 0.0, None)
        return np.clip(np.asarray(X_10km[idx_10km_full], dtype=np.float32), 0.0, data.MAX_MMH)[:, None]

    pp = paths.preds_path(model_key, "test")
    if not pp.exists():
        return None
    arr = np.load(pp, mmap_mode="r")
    return np.clip(np.asarray(arr[idx_10km_eval], dtype=np.float32), 0.0, None)


def _load_4km_pred_flood(
    model_key: str,
    idx_radar_eval: np.ndarray | None,
    idx_radar_full: np.ndarray,
    X_radar: np.ndarray,
) -> np.ndarray | None:
    """Load (K, M, H, W) float32 native 4 km radar predictions for flood hours, or None if missing."""
    pp = paths.preds_path(model_key, "test")
    if pp.exists() and idx_radar_eval is not None:
        arr = np.load(pp, mmap_mode="r")
        return np.clip(np.asarray(arr[idx_radar_eval], dtype=np.float32), 0.0, None)
    if model_key == "radar_bilinear":
        return np.clip(np.asarray(X_radar[idx_radar_full], dtype=np.float32), 0.0, data.MAX_MMH)[:, None]
    return None


def run_flood_study(
    allow_test: bool = False,
    n_panel_hours: int = 5,
    primary_diffusion: str = "diffusion_residual",
    make_companion: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run the full T6 Chungcheong flood study against masked 4 km radar.

    Writes:
      1. `metrics/t6_flood_vs_radar.json`
      2. `figures/t6_flood_panels.png`
      3. `figures/t6_flood_timeseries.png`
      4. `figures/t6_flood_vs_radar_summary.png`
      5. `figures/t6_flood_10km_vs_4km_radar.png` (if `radar_diffusion` preds exist)
    """
    # 1. Load frozen 2023 test splits (enforces --allow-test lock)
    X_10km, Y_10km, t_10km = data.load_split("test", allow_test=allow_test)
    eidx_10km = np.load(paths.eval_idx_path("test"))

    X_radar, Y_radar, M_radar, t_radar = radar.load_radar_split("test", allow_test=allow_test)
    eidx_radar_p = radar.eval_idx_path("test")
    eidx_radar = np.load(eidx_radar_p) if eidx_radar_p.exists() else None

    spec = radar.load_crop_spec()
    lat4, lon4 = spec.lat, spec.lon

    # 2. Strictly align UTC timestamps in 2023-07-13T00 .. 2023-07-16T23
    aligned = align_flood_timestamps(
        t_10km_full=t_10km,
        eidx_10km=eidx_10km,
        t_radar_full=t_radar,
        eidx_radar=eidx_radar,
    )

    radar_y = np.clip(np.asarray(Y_radar[aligned.idx_radar_full], dtype=np.float32), 0.0, None)
    radar_m = np.asarray(M_radar[aligned.idx_radar_full], dtype=bool)
    if lat4.shape != radar_y.shape[1:]:
        raise ValueError(f"Radar grid shape {lat4.shape} != Y_test shape {radar_y.shape[1:]}")

    in_10km = domain_mask_10km(lat4, lon4)
    eval_mask = radar_m & in_10km[None, :, :]
    radar_y_masked = np.where(eval_mask, radar_y, 0.0)

    truth_stats = radar_truth_stats(radar_y_masked, eval_mask)
    radar_ts = compute_hourly_series(radar_y_masked[:, None], eval_mask)
    selected_rows = select_peak_hours(
        aligned.timestamps, radar_ts["domain_mean"], n_hours=n_panel_hours
    )

    # 3. Interpolate & score all available 10 km models + PARDIG + ERA5
    models_10km_metrics: dict[str, Any] = {}
    model_series: dict[str, dict[str, np.ndarray]] = {}
    panel_cache: dict[str, np.ndarray] = {}
    missing_models: list[str] = []

    # Determine which diffusion model is primary for panels/timeseries
    avail_primary_diff = primary_diffusion
    if not paths.preds_path(avail_primary_diff, "test").exists():
        alt = "diffusion" if primary_diffusion != "diffusion" else "diffusion_residual"
        if paths.preds_path(alt, "test").exists():
            avail_primary_diff = alt

    keep_for_panels = {"era5", "pardig", "unet", "gan", avail_primary_diff}

    for key, label in MODELS_10KM:
        pred_10 = _load_10km_pred_flood(
            key, aligned.idx_10km_eval, aligned.idx_10km_full, X_10km, Y_10km
        )
        if pred_10 is None:
            missing_models.append(key)
            continue
        pred_4 = interpolate_10km_to_radar(pred_10, lat4, lon4)
        models_10km_metrics[key] = score_against_radar(
            pred_4, radar_y_masked, eval_mask, label=label, grid_group="10km_to_4km"
        )
        if key in keep_for_panels or key in ("diffusion", "diffusion_residual"):
            model_series[key] = compute_hourly_series(pred_4, eval_mask)
        if key in keep_for_panels:
            panel_cache[key] = pred_4
        del pred_10
        if key not in keep_for_panels:
            del pred_4

    # 4. Score optional native 4 km radar models
    models_4km_metrics: dict[str, Any] = {}
    radar_diff_4km: np.ndarray | None = None
    era5_4km_native: np.ndarray | None = None

    for key, label in MODELS_4KM:
        pred_4 = _load_4km_pred_flood(
            key, aligned.idx_radar_eval, aligned.idx_radar_full, X_radar
        )
        if pred_4 is None:
            missing_models.append(key)
            continue
        models_4km_metrics[key] = score_against_radar(
            pred_4, radar_y_masked, eval_mask, label=label, grid_group="native_4km"
        )
        if key == "radar_diffusion":
            model_series[key] = compute_hourly_series(pred_4, eval_mask)
            radar_diff_4km = pred_4
        elif key == "radar_bilinear":
            era5_4km_native = pred_4
        else:
            del pred_4

    # 5. Build figures
    diff_label_short = "Diffusion (Res.)" if avail_primary_diff == "diffusion_residual" else "Diffusion (Dir.)"
    panel_cols: list[tuple[str, np.ndarray, bool]] = []
    if "era5" in panel_cache:
        panel_cols.append(("ERA5\n(10 km bilinear)", panel_cache["era5"][:, 0], False))
    if "unet" in panel_cache:
        panel_cols.append(("U-Net", panel_cache["unet"][:, 0], False))
    if "gan" in panel_cache:
        m_gan = panel_cache["gan"].shape[1]
        panel_cols.append((f"GAN\n(M={m_gan} mean)", panel_cache["gan"].mean(axis=1), False))
    if avail_primary_diff in panel_cache:
        diff_arr = panel_cache[avail_primary_diff]
        m_diff = diff_arr.shape[1]
        panel_cols.append((f"{diff_label_short}\n(M={m_diff} mean)", diff_arr.mean(axis=1), False))
        panel_cols.append((f"{diff_label_short}\n(M={m_diff} spread)", diff_arr.std(axis=1), True))
    if "pardig" in panel_cache:
        panel_cols.append(("PARDIG\n(10 km target)", panel_cache["pardig"][:, 0], False))
    panel_cols.append(("RRBF-KMA Radar\n(4 km truth)", radar_y_masked, False))

    fig_paths: dict[str, str] = {}
    p_panels = plot_flood_panels(
        panel_cols,
        eval_mask,
        aligned.timestamps,
        lat4,
        lon4,
        selected_rows,
        primary_diff_label=diff_label_short,
    )
    fig_paths["panels"] = str(p_panels)

    p_ts = plot_flood_timeseries(
        aligned.timestamps,
        radar_ts,
        model_series,
        selected_rows,
        primary_diff_key=avail_primary_diff,
    )
    fig_paths["timeseries"] = str(p_ts)

    # Assemble JSON report before summary figure so summary reads directly from it
    ts_iso = [str(t)[:16] for t in aligned.timestamps]
    report: dict[str, Any] = _json_clean({
        "ticket": "T6",
        "git_commit": _git_commit(),
        "event": {
            "name": "Chungcheong flood",
            "window_start_utc": str(FLOOD_START)[:16],
            "window_end_utc": str(FLOOD_END)[:16],
            "first_utc": ts_iso[0],
            "last_utc": ts_iso[-1],
            "n_hours": int(len(aligned.timestamps)),
            "radar_grid_shape": [int(lat4.shape[0]), int(lat4.shape[1])],
            "radar_lat_range": [round(float(lat4.min()), 3), round(float(lat4.max()), 3)],
            "radar_lon_range": [round(float(lon4.min()), 3), round(float(lon4.max()), 3)],
            "in_10km_domain_frac": round(float(in_10km.mean()), 4),
            "primary_diffusion_model": avail_primary_diff,
            "selected_panel_hours_utc": [ts_iso[int(i)] for i in selected_rows],
            "missing_optional_models": missing_models,
        },
        "radar_truth": truth_stats,
        "models_10km": models_10km_metrics,
        "models_4km": models_4km_metrics,
        "hourly_timeseries": {
            "timestamps_utc": ts_iso,
            "radar_domain_mean": radar_ts["domain_mean"].tolist(),
            "radar_peak": radar_ts["peak_ens_mean"].tolist(),
            "models": {
                k: {
                    "domain_mean": v["domain_mean"].tolist(),
                    "peak_member_mean": v["peak_member_mean"].tolist(),
                    "domain_mean_min": v["domain_mean_min"].tolist(),
                    "domain_mean_max": v["domain_mean_max"].tolist(),
                    "peak_member_min": v["peak_member_min"].tolist(),
                    "peak_member_max": v["peak_member_max"].tolist(),
                }
                for k, v in model_series.items()
            },
        },
        "figures": fig_paths,
    })

    p_summary = plot_flood_summary(report)
    fig_paths["summary"] = str(p_summary)

    if make_companion and radar_diff_4km is not None and avail_primary_diff in panel_cache:
        era5_for_comp = era5_4km_native if era5_4km_native is not None else panel_cache["era5"]
        p_comp = plot_10km_vs_4km_companion(
            era5_for_comp,
            panel_cache[avail_primary_diff],
            radar_diff_4km,
            radar_y_masked,
            eval_mask,
            aligned.timestamps,
            lat4,
            lon4,
            selected_rows,
            primary_diff_label=f"10 km {diff_label_short}",
        )
        fig_paths["comparison_10km_vs_4km"] = str(p_comp)

    report["figures"] = fig_paths

    # 6. Write metrics JSON
    json_path = Path(out_json) if out_json is not None else metrics_out_path()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {json_path}")
    for name, fpath in fig_paths.items():
        print(f"wrote {name}: {fpath}")
    print()
    print(format_markdown_table(report))

    return report


def main() -> None:
    p = argparse.ArgumentParser(
        description="T6 Chungcheong flood case study (Jul 13-16, 2023) vs 4 km RRBF-KMA radar."
    )
    p.add_argument(
        "--allow-test",
        action="store_true",
        help="Required to unlock 2023 test split (CLAUDE.md section 4).",
    )
    p.add_argument(
        "--n-hours",
        type=int,
        default=5,
        help="Number of peak flood hours for the spatial panel rows (default: 5).",
    )
    p.add_argument(
        "--primary-diffusion",
        default="diffusion_residual",
        choices=("diffusion_residual", "diffusion"),
        help="Primary 10 km diffusion model shown in panels & timeseries (default: diffusion_residual).",
    )
    p.add_argument(
        "--no-companion",
        action="store_true",
        help="Skip optional 10 km vs 4 km radar diffusion companion figure.",
    )
    a = p.parse_args()
    run_flood_study(
        allow_test=a.allow_test,
        n_panel_hours=a.n_hours,
        primary_diffusion=a.primary_diffusion,
        make_companion=not a.no_companion,
    )


if __name__ == "__main__":
    main()
