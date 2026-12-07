"""T4 RRBF-KMA 4 km radar extraction and alignment helpers (CLAUDE.md sections 3 and 8).

Owner: T4.

All Drive paths derive from `aml.paths.root()` and `aml.paths.figures_dir()`.
Never writes to `data/` (owned by T1). Importing this module never touches Drive
or the network.

Key dataset traps handled here (CLAUDE.md section 3):
- RRBF-KMA timestamps are KST (UTC+9): subtract 9 hours and average six 10-minute
  frames (`:10, :20, :30, :40, :50, +1h:00` UTC) into each UTC hour ending at T.
- Fill / no-data values outside radar coverage are masked BEFORE block and time
  averaging, and stored via a separate boolean `mask` while invalid `Y` pixels are
  set to 0.0 (zero NaNs or negative fill values on disk).
- Do NOT reproject the radar: 8 x 8 block-average on the native Lambert Conformal
  grid (2881 x 2305 -> 360 x 288 at 4 km), crop a fixed 128 x 128 box centered on
  central Korea / Chungcheong (36.5 N, 127.5 E), and bilinearly interpolate coarse
  ARCO-ERA5 precipitation onto the cropped radar lat/lon coordinates.
"""
from __future__ import annotations

import http.client
import io
import json
import math
import os
import re
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from aml import data, paths

# Zenodo records for RRBF-KMA (Ryu et al., ESSD 2026)
ZENODO_PART1_ID = "19491708"  # 2016-2020
ZENODO_PART2_ID = "19562910"  # 2021-2024 + grid definition & metadata
ZENODO_API_TMPL = "https://zenodo.org/api/records/{record_id}"
ARCO_ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

TARGET_YEARS = tuple(range(2016, 2024))
TARGET_MONTHS = (6, 7, 8, 9)  # June-September warm season
ALL_MONTHS = tuple(f"{y}{m:02d}" for y in TARGET_YEARS for m in TARGET_MONTHS)

BLOCK_SIZE = 8
CROP_SIZE = 128
CENTER_LAT = 36.5  # Central Korea / Chungcheong
CENTER_LON = 127.5
KST_OFFSET = np.timedelta64(9, "h")
MAX_VALID_MMH = 500.0  # physical upper bound; catches unmasked positive fill sentinels
MIN_BLOCK_VALID_FRAC = 0.5  # >= 32 / 64 sub-pixels valid inside a 4 km cell
MIN_HOUR_FRAMES = 6  # six 10-min frames per complete UTC hour
MIN_PIXEL_VALID_FRAMES = 4  # require >= 4 valid frames per pixel within an hour
ERA5_PAD_DEG = 0.75
ALIGN_TIME_UTC = np.datetime64("2023-07-15T00:00", "ns")
RADAR_MAX_MMH = 150.0  # 4 km radar extremes reach ~150 mm/h (unlike PARDIG's 75 mm/h cap)
RADAR_LOG_MAX = float(np.log1p(RADAR_MAX_MMH))

_TS_RE = re.compile(r"(\d{12})\.nc4?$")
_RR_CANDIDATES = ("RR", "rr", "rain_rate", "rainfall", "precip", "precipitation")
_LAT_CANDIDATES = ("lat", "latitude", "LAT", "LATITUDE", "y_lat", "XLAT", "grid_lat")
_LON_CANDIDATES = ("lon", "longitude", "LON", "LONGITUDE", "x_lon", "XLONG", "grid_lon")


# ---------------------------------------------------------------------- paths

def radar_dir() -> Path:
    return paths.root() / "radar"


def monthly_dir() -> Path:
    return radar_dir() / "monthly"


def month_path(ym: str) -> Path:
    return monthly_dir() / f"{ym}.npz"


def grid_cache_path() -> Path:
    return radar_dir() / f"grid_4km_{CROP_SIZE}x{CROP_SIZE}.npz"


def raw_grid_dir() -> Path:
    return radar_dir() / "grid_raw"


def gate_report_path() -> Path:
    return radar_dir() / "gate_report.json"


def catalog_cache_path() -> Path:
    return radar_dir() / "zenodo_catalog.json"


def alignment_figure_path() -> Path:
    return paths.figures_dir() / "t4_radar_alignment.png"


def splits_dir() -> Path:
    return radar_dir() / "splits"


def split_file(kind: str, split: str) -> Path:
    """kind in {'X', 'Y', 'M', 't'}, split in {'train', 'val', 'test'}."""
    return splits_dir() / f"{kind}_{split}.npy"


def idx_train_path() -> Path:
    return splits_dir() / "idx_train.npy"


def eval_idx_path(split: str) -> Path:
    return splits_dir() / f"eval_idx_{split}.npy"


# ------------------------------------------------------------ grid & cropping

@dataclass(frozen=True)
class CropSpec:
    """Fixed 4 km 128 x 128 crop window and native-grid orientation metadata."""

    native_shape: tuple[int, int]  # (ny, nx) after optional transpose/flip
    grid4_shape: tuple[int, int]  # (ny // 8, nx // 8)
    y0: int
    y1: int
    x0: int
    x1: int
    transpose: bool
    flip_y: bool
    flip_x: bool
    lat: np.ndarray  # (128, 128) float32
    lon: np.ndarray  # (128, 128) float32

    @property
    def native_y_slice(self) -> slice:
        return slice(self.y0 * BLOCK_SIZE, self.y1 * BLOCK_SIZE)

    @property
    def native_x_slice(self) -> slice:
        return slice(self.x0 * BLOCK_SIZE, self.x1 * BLOCK_SIZE)

    def raw_slices(self) -> tuple[slice, slice]:
        """Return (row_slice, col_slice) in the un-oriented raw file coordinates."""
        h, w = self.native_shape
        ny0, ny1 = self.y0 * BLOCK_SIZE, self.y1 * BLOCK_SIZE
        nx0, nx1 = self.x0 * BLOCK_SIZE, self.x1 * BLOCK_SIZE
        iy0, iy1 = (h - ny1, h - ny0) if self.flip_y else (ny0, ny1)
        ix0, ix1 = (w - nx1, w - nx0) if self.flip_x else (nx0, nx1)
        if self.transpose:
            return slice(ix0, ix1), slice(iy0, iy1)
        return slice(iy0, iy1), slice(ix0, ix1)


def orient_grid(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, bool, bool]:
    """Ensure lat increases along axis 0 (south->north) and lon along axis 1 (west->east).

    Only axis transposition and axis reversal are ever applied (never reprojection).
    Returns (lat, lon, transpose, flip_y, flip_x).
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat.ndim != 2 or lon.ndim != 2 or lat.shape != lon.shape:
        raise ValueError(f"expected matching 2D lat/lon grids, got {lat.shape} and {lon.shape}")

    mid_y, mid_x = lat.shape[0] // 2, lat.shape[1] // 2
    dlat_y = abs(float(np.nanmedian(lat[-1, :] - lat[0, :])))
    dlat_x = abs(float(np.nanmedian(lat[:, -1] - lat[:, 0])))
    transpose = dlat_x > dlat_y
    if transpose:
        lat, lon = lat.T, lon.T
        mid_y, mid_x = lat.shape[0] // 2, lat.shape[1] // 2

    flip_y = bool(np.nanmedian(lat[0, :]) > np.nanmedian(lat[-1, :]))
    if flip_y:
        lat, lon = lat[::-1, :], lon[::-1, :]

    flip_x = bool(np.nanmedian(lon[:, 0]) > np.nanmedian(lon[:, -1]))
    if flip_x:
        lat, lon = lat[:, ::-1], lon[:, ::-1]

    # Sanity check: after orientation, mid column lat should rise and mid row lon should rise
    if not (lat[-1, mid_x] > lat[0, mid_x] and lon[mid_y, -1] > lon[mid_y, 0]):
        raise ValueError("could not orient radar lat/lon grid monotonically")

    return np.ascontiguousarray(lat), np.ascontiguousarray(lon), transpose, flip_y, flip_x


def apply_orientation(arr: np.ndarray, transpose: bool, flip_y: bool, flip_x: bool) -> np.ndarray:
    """Apply the same non-reprojecting axis orientation used on lat/lon to a 2D RR frame."""
    out = np.asarray(arr)
    if out.ndim != 2:
        raise ValueError(f"expected 2D frame, got shape {out.shape}")
    if transpose:
        out = out.T
    if flip_y:
        out = out[::-1, :]
    if flip_x:
        out = out[:, ::-1]
    return out


def block_average(arr: np.ndarray, block: int = BLOCK_SIZE,
                  min_valid_frac: float = MIN_BLOCK_VALID_FRAC) -> np.ndarray:
    """Block-average a 2D array by (block x block), masking NaNs before averaging.

    Trailing remainder rows/columns (e.g. 2881 -> 2880, 2305 -> 2304) are trimmed.
    Cells with fewer than `ceil(min_valid_frac * block**2)` valid pixels become NaN.
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected 2D array, got {a.shape}")
    h = (a.shape[0] // block) * block
    w = (a.shape[1] // block) * block
    if h == 0 or w == 0:
        raise ValueError(f"array shape {a.shape} smaller than block size {block}")
    trimmed = a[:h, :w].reshape(h // block, block, w // block, block)
    valid = np.isfinite(trimmed)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, trimmed, 0.0).sum(axis=(1, 3), dtype=np.float64)
    min_count = max(1, int(np.ceil(min_valid_frac * block * block)))
    out = np.full((h // block, w // block), np.nan, dtype=np.float32)
    ok = count >= min_count
    out[ok] = (total[ok] / count[ok]).astype(np.float32)
    return out


def build_crop_spec(native_lat: np.ndarray, native_lon: np.ndarray,
                    crop_size: int = CROP_SIZE,
                    center_lat: float = CENTER_LAT,
                    center_lon: float = CENTER_LON,
                    block: int = BLOCK_SIZE) -> CropSpec:
    """Compute the fixed 4 km crop window centered on central Korea / Chungcheong."""
    lat_o, lon_o, transpose, flip_y, flip_x = orient_grid(native_lat, native_lon)
    lat4 = block_average(lat_o, block=block, min_valid_frac=1.0)
    lon4 = block_average(lon_o, block=block, min_valid_frac=1.0)
    h4, w4 = lat4.shape
    if h4 < crop_size or w4 < crop_size:
        raise ValueError(f"4 km grid {(h4, w4)} is smaller than crop_size {crop_size}")

    cos_lat = np.cos(np.deg2rad(center_lat))
    dist2 = (lat4 - center_lat) ** 2 + ((lon4 - center_lon) * cos_lat) ** 2
    cy, cx = np.unravel_index(int(np.nanargmin(dist2)), dist2.shape)

    y0 = int(np.clip(cy - crop_size // 2, 0, h4 - crop_size))
    x0 = int(np.clip(cx - crop_size // 2, 0, w4 - crop_size))
    y1, x1 = y0 + crop_size, x0 + crop_size

    return CropSpec(
        native_shape=lat_o.shape,
        grid4_shape=(h4, w4),
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        transpose=transpose,
        flip_y=flip_y,
        flip_x=flip_x,
        lat=np.ascontiguousarray(lat4[y0:y1, x0:x1], dtype=np.float32),
        lon=np.ascontiguousarray(lon4[y0:y1, x0:x1], dtype=np.float32),
    )


def save_crop_spec(spec: CropSpec, path: Path | None = None) -> Path:
    path = Path(path) if path is not None else grid_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        native_shape=np.array(spec.native_shape, dtype=np.int64),
        grid4_shape=np.array(spec.grid4_shape, dtype=np.int64),
        crop_bounds=np.array([spec.y0, spec.y1, spec.x0, spec.x1], dtype=np.int64),
        flags=np.array([spec.transpose, spec.flip_y, spec.flip_x], dtype=bool),
        lat=spec.lat.astype(np.float32),
        lon=spec.lon.astype(np.float32),
    )
    os.replace(tmp, path)
    return path


def load_crop_spec(path: Path | None = None) -> CropSpec:
    path = Path(path) if path is not None else grid_cache_path()
    with np.load(path, allow_pickle=False) as z:
        ny, nx = map(int, z["native_shape"])
        h4, w4 = map(int, z["grid4_shape"])
        y0, y1, x0, x1 = map(int, z["crop_bounds"])
        transpose, flip_y, flip_x = map(bool, z["flags"])
        lat = z["lat"].astype(np.float32)
        lon = z["lon"].astype(np.float32)
    return CropSpec(
        native_shape=(ny, nx),
        grid4_shape=(h4, w4),
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        transpose=transpose,
        flip_y=flip_y,
        flip_x=flip_x,
        lat=lat,
        lon=lon,
    )


def crop_and_coarsen_frame(rr_native: np.ndarray, spec: CropSpec,
                           block: int = BLOCK_SIZE,
                           min_valid_frac: float = MIN_BLOCK_VALID_FRAC) -> np.ndarray:
    """Orient a raw native RR frame, mask invalid values, crop, and 8x8 block-average.

    Slicing the native grid to [8*y0:8*y1, 8*x0:8*x1] before 8x8 block averaging
    is bit-for-bit identical to full-grid block averaging followed by [y0:y1, x0:x1],
    while cutting memory and compute by ~6.3x.
    """
    oriented = apply_orientation(rr_native, spec.transpose, spec.flip_y, spec.flip_x)
    if oriented.shape != spec.native_shape:
        raise ValueError(f"RR frame shape {oriented.shape} != expected {spec.native_shape}")
    sub = oriented[spec.native_y_slice, spec.native_x_slice]
    cleaned = mask_radar_fill_values(sub)
    return block_average(cleaned, block=block, min_valid_frac=min_valid_frac)


# ------------------------------------------------ fill masking & timestamps

def mask_radar_fill_values(rr_mmh: np.ndarray,
                           fill_values: Iterable[float] = (),
                           max_valid_mmh: float = MAX_VALID_MMH) -> np.ndarray:
    """Return float32 array with fill / out-of-range / non-finite pixels set to NaN."""
    arr = np.asarray(rr_mmh, dtype=np.float32).copy()
    bad = ~np.isfinite(arr) | (arr < 0.0) | (arr > max_valid_mmh)
    for fv in fill_values:
        if fv is not None and np.isfinite(fv):
            bad |= np.isclose(arr, float(fv), rtol=0.0, atol=1e-4)
    arr[bad] = np.nan
    return arr


def parse_kst_timestamp(filename: str) -> np.datetime64 | None:
    """Parse YYYYMMDDHHmm (KST) from a member path like '.../Radar_Gauge_RRBF_202307150900.nc'."""
    m = _TS_RE.search(filename)
    if not m:
        return None
    s = m.group(1)
    iso = f"{s[0:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}"
    return np.datetime64(iso, "m")


def kst_to_utc_hour_ending(t_kst: np.datetime64) -> np.datetime64:
    """Convert a 10-min KST timestamp to the UTC hour ending at T (datetime64[ns]).

    Example: 2023-07-15 08:10..09:00 KST -> 2023-07-14 23:10..2023-07-15 00:00 UTC
    -> all six frames map to hour ending at 2023-07-15T00:00 UTC.
    """
    t_utc = np.asarray(t_kst, dtype="datetime64[m]") - KST_OFFSET
    shifted = t_utc - np.timedelta64(1, "m")
    hour_floor = shifted.astype("datetime64[h]")
    return (hour_floor + np.timedelta64(1, "h")).astype("datetime64[ns]")


# ----------------------------------------------------------- NetCDF / HDF5 IO

def _pick_var(available: Iterable[str], candidates: tuple[str, ...]) -> str:
    avail = list(available)
    lower_map = {k.lower(): k for k in avail}
    for c in candidates:
        if c in avail:
            return c
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    raise KeyError(f"none of {candidates} found in variables {avail}")


def _attr_scalar(attrs, key: str):
    if key not in attrs:
        return None
    val = attrs[key]
    arr = np.asarray(val)
    if arr.size == 0:
        return None
    return arr.flat[0].item()


def _slice_2d_var(var, raw_slices: tuple[slice, slice] | None) -> np.ndarray:
    """Read a 2D (or leading-singleton 3D) variable, optionally slicing its last 2 axes."""
    if raw_slices is None:
        return np.squeeze(np.asarray(var[:]))
    rs, cs = raw_slices
    ndim = len(var.shape)
    if ndim == 2:
        return np.asarray(var[rs, cs])
    idx = (0,) * (ndim - 2) + (rs, cs)
    return np.squeeze(np.asarray(var[idx]))


def _is_rrbf_double_packed(raw_arr: np.ndarray, fill_val, scale_factor) -> bool:
    """Detect upstream RRBF-KMA double-packing (int16 with scale_factor=0.1 packed x100).

    Verified on Zenodo Part 1 (201606) and Part 2 (202307): headers carry _FillValue=-999
    and scale_factor=0.1, while raw int16 values hold -9900 for no-data (-99.0 x 100) and
    multiples of 10 for 0.1 mm/h rain rates (e.g. 11490 = 114.9 mm/h).
    """
    if not np.issubdtype(raw_arr.dtype, np.integer):
        return False
    if scale_factor is None or not np.isclose(float(scale_factor), 0.1, rtol=0.0, atol=1e-6):
        return False
    if fill_val is not None and int(fill_val) == -999:
        return True
    return bool((raw_arr == -9900).any())


def _decode_raw_array(raw: np.ndarray, fill_val, missing_val, scale_factor, add_offset,
                      fix_rrbf_double_pack: bool = False) -> np.ndarray:
    """Mask raw fill values BEFORE applying scale_factor and add_offset."""
    raw_arr = np.asarray(raw)
    mask = np.zeros(raw_arr.shape, dtype=bool)
    if np.issubdtype(raw_arr.dtype, np.floating):
        mask |= ~np.isfinite(raw_arr)
    for fv in (fill_val, missing_val):
        if fv is None:
            continue
        if np.issubdtype(raw_arr.dtype, np.floating):
            if np.isfinite(fv):
                mask |= np.isclose(raw_arr, float(fv), rtol=0.0, atol=1e-6)
        else:
            mask |= (raw_arr == fv)

    eff_scale = scale_factor
    if fix_rrbf_double_pack and _is_rrbf_double_packed(raw_arr, fill_val, scale_factor):
        mask |= (raw_arr == -9900)
        eff_scale = float(scale_factor) * 0.1  # 0.1 -> 0.01 (true mm/h)

    out = raw_arr.astype(np.float32)
    if eff_scale is not None:
        out = out * np.float32(eff_scale)
    if add_offset is not None:
        out = out + np.float32(add_offset)
    out[mask] = np.nan
    return out


def _read_nc_with_netcdf4(
    source: Path | bytes,
    var_sets: tuple[tuple[str, ...], ...],
    raw_slices: tuple[slice, slice] | None = None,
    fix_rrbf_double_pack: bool = False,
) -> list[np.ndarray]:
    import netCDF4

    if isinstance(source, (bytes, bytearray)):
        ds = netCDF4.Dataset("inmemory.nc", mode="r", memory=source)
    else:
        ds = netCDF4.Dataset(str(source), mode="r")
    try:
        out = []
        for cands in var_sets:
            name = _pick_var(ds.variables.keys(), cands)
            v = ds.variables[name]
            v.set_auto_maskandscale(False)
            attrs = {k: getattr(v, k) for k in v.ncattrs()}
            raw = _slice_2d_var(v, raw_slices)
            arr = _decode_raw_array(
                raw,
                _attr_scalar(attrs, "_FillValue"),
                _attr_scalar(attrs, "missing_value"),
                _attr_scalar(attrs, "scale_factor"),
                _attr_scalar(attrs, "add_offset"),
                fix_rrbf_double_pack=fix_rrbf_double_pack,
            )
            out.append(np.squeeze(arr))
        return out
    finally:
        ds.close()


def _read_nc_with_h5py(
    source: Path | bytes,
    var_sets: tuple[tuple[str, ...], ...],
    raw_slices: tuple[slice, slice] | None = None,
    fix_rrbf_double_pack: bool = False,
) -> list[np.ndarray]:
    import h5py

    fh = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with h5py.File(fh, "r") as f:
        keys = [k for k in f.keys() if isinstance(f[k], h5py.Dataset)]
        out = []
        for cands in var_sets:
            name = _pick_var(keys, cands)
            dset = f[name]
            attrs = dset.attrs
            raw = _slice_2d_var(dset, raw_slices)
            arr = _decode_raw_array(
                raw,
                _attr_scalar(attrs, "_FillValue"),
                _attr_scalar(attrs, "missing_value"),
                _attr_scalar(attrs, "scale_factor"),
                _attr_scalar(attrs, "add_offset"),
                fix_rrbf_double_pack=fix_rrbf_double_pack,
            )
            out.append(np.squeeze(arr))
        return out


def _read_nc_with_scipy(
    source: Path | bytes,
    var_sets: tuple[tuple[str, ...], ...],
    raw_slices: tuple[slice, slice] | None = None,
    fix_rrbf_double_pack: bool = False,
) -> list[np.ndarray]:
    from scipy.io import netcdf_file

    fh = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with netcdf_file(fh, mode="r", mmap=False) as f:
        out = []
        for cands in var_sets:
            name = _pick_var(f.variables.keys(), cands)
            v = f.variables[name]
            attrs = v._attributes
            raw = _slice_2d_var(v.data, raw_slices).copy()
            arr = _decode_raw_array(
                raw,
                _attr_scalar(attrs, "_FillValue"),
                _attr_scalar(attrs, "missing_value"),
                _attr_scalar(attrs, "scale_factor"),
                _attr_scalar(attrs, "add_offset"),
                fix_rrbf_double_pack=fix_rrbf_double_pack,
            )
            out.append(np.squeeze(arr))
        return out


def read_nc_arrays(
    source: Path | bytes,
    *var_candidate_sets: tuple[str, ...],
    raw_slices: tuple[slice, slice] | None = None,
    fix_rrbf_double_pack: bool = False,
) -> list[np.ndarray]:
    """Read one or more 2D variables from a NetCDF3/NetCDF4 file or raw bytes.

    Tries netCDF4 -> h5py -> scipy.io.netcdf_file so it works both in Colab (NetCDF4/HDF5)
    and in lightweight CPU test environments (NetCDF3 via scipy).
    """
    errors: list[str] = []
    for name, reader in (
        ("netCDF4", _read_nc_with_netcdf4),
        ("h5py", _read_nc_with_h5py),
        ("scipy", _read_nc_with_scipy),
    ):
        try:
            return reader(
                source, var_candidate_sets,
                raw_slices=raw_slices, fix_rrbf_double_pack=fix_rrbf_double_pack,
            )
        except ImportError as exc:
            errors.append(f"{name}: not installed ({exc})")
        except KeyError:
            raise
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Failed to read NetCDF data with netCDF4/h5py/scipy. "
        "On Colab, install netCDF4 (`pip install -q netCDF4`). Details: " + "; ".join(errors)
    )


def read_rr_frame(source: Path | bytes,
                  raw_slices: tuple[slice, slice] | None = None) -> np.ndarray:
    """Read variable `RR` (mm/h) from one 10-minute NetCDF file/bytes, masking fill values."""
    (rr,) = read_nc_arrays(
        source, _RR_CANDIDATES, raw_slices=raw_slices, fix_rrbf_double_pack=True
    )
    return mask_radar_fill_values(rr)


def load_native_grid(grid_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load native 2D (lat, lon) arrays from a Part 2 grid file (.nc, .npz, .tar.gz, or .zip)."""
    p = Path(grid_path)
    name = p.name.lower()

    if name.endswith(".npz"):
        with np.load(p, allow_pickle=False) as z:
            lat_k = _pick_var(z.files, _LAT_CANDIDATES)
            lon_k = _pick_var(z.files, _LON_CANDIDATES)
            return np.squeeze(z[lat_k]), np.squeeze(z[lon_k])

    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(p, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                mlow = member.name.lower()
                if mlow.endswith((".nc", ".nc4", ".h5")):
                    raw = tf.extractfile(member).read()
                    lat, lon = read_nc_arrays(raw, _LAT_CANDIDATES, _LON_CANDIDATES)
                    return lat, lon
                if mlow.endswith(".npz"):
                    raw = tf.extractfile(member).read()
                    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                        return np.squeeze(z[_pick_var(z.files, _LAT_CANDIDATES)]), np.squeeze(
                            z[_pick_var(z.files, _LON_CANDIDATES)]
                        )
        raise FileNotFoundError(f"no .nc or .npz grid file found inside {p}")

    if name.endswith(".zip"):
        with zipfile.ZipFile(p, "r") as zf:
            for member in zf.namelist():
                mlow = member.lower()
                if mlow.endswith((".nc", ".nc4", ".h5")):
                    lat, lon = read_nc_arrays(zf.read(member), _LAT_CANDIDATES, _LON_CANDIDATES)
                    return lat, lon
                if mlow.endswith(".npz"):
                    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as z:
                        return np.squeeze(z[_pick_var(z.files, _LAT_CANDIDATES)]), np.squeeze(
                            z[_pick_var(z.files, _LON_CANDIDATES)]
                        )
        raise FileNotFoundError(f"no .nc or .npz grid file found inside {p}")

    lat, lon = read_nc_arrays(p, _LAT_CANDIDATES, _LON_CANDIDATES)
    return lat, lon


# ----------------------------------------------------------- Zenodo helpers

def fetch_zenodo_files(record_id: str, timeout: int = 90, retries: int = 5) -> dict[str, dict]:
    """Query Zenodo REST API with retry/backoff and return {filename: {url, size, checksum}}."""
    url = ZENODO_API_TMPL.format(record_id=record_id)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aml-downscaling-t4/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            files = {}
            for entry in payload.get("files", []):
                key = entry.get("key") or entry.get("filename")
                link = entry.get("links", {}).get("self") or entry.get("links", {}).get("content")
                if not link:
                    link = f"https://zenodo.org/records/{record_id}/files/{key}?download=1"
                files[key] = {
                    "url": link,
                    "size": int(entry.get("size", 0)),
                    "checksum": entry.get("checksum"),
                    "record_id": record_id,
                }
            return files
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_err = exc
            if attempt < retries:
                wait = 5 * attempt
                print(f"Zenodo API retry {attempt}/{retries} for {record_id} after {exc}; sleeping {wait}s ...", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"Failed querying Zenodo record {record_id} after {retries} attempts: {last_err}")


def resolve_zenodo_catalog(use_cache: bool = True) -> dict[str, dict]:
    """Return combined file catalog across RRBF-KMA Part 1 and Part 2 Zenodo records."""
    cache = catalog_cache_path()
    if use_cache and cache.exists():
        try:
            cached = json.loads(cache.read_text())
            if isinstance(cached, dict) and len(cached) >= len(ALL_MONTHS):
                return cached
        except Exception:
            pass
    catalog = {}
    for rid in (ZENODO_PART1_ID, ZENODO_PART2_ID):
        catalog.update(fetch_zenodo_files(rid))
    if use_cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(catalog, indent=2) + "\n")
            os.replace(tmp, cache)
        except OSError:
            pass
    return catalog


def find_grid_filename(catalog: dict[str, dict]) -> str:
    """Identify the supplementary lat/lon grid file in the Zenodo Part 2 catalog."""
    monthly_re = re.compile(r"^\d{6}\.tar\.gz$")
    non_monthly = [k for k in catalog if not monthly_re.match(k)]

    def _score(name: str) -> tuple[int, int]:
        low = name.lower()
        ext_rank = 2 if low.endswith((".nc", ".nc4", ".h5", ".npz")) else (
            1 if low.endswith((".tar.gz", ".tgz", ".zip")) else 0
        )
        kw_hits = sum(kw in low for kw in ("grid", "lat", "lon", "coord", "domain", "lcc", "geo"))
        return (ext_rank, kw_hits)

    candidates = [k for k in non_monthly if _score(k)[0] > 0]
    if not candidates:
        raise FileNotFoundError(
            f"Could not find a grid file in Zenodo catalog. Non-monthly files: {non_monthly}"
        )
    candidates.sort(key=lambda k: (_score(k), k), reverse=True)
    return candidates[0]


def download_file(
    url: str,
    dst: Path,
    retries: int = 5,
    chunk_bytes: int = 4 * 1024 * 1024,
    expected_size: int | None = None,
) -> Path:
    """Stream-download a URL to dst atomically with HTTP Range resume and retry/backoff."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            if expected_size and existing == expected_size:
                os.replace(tmp, dst)
                return dst
            headers = {"User-Agent": "aml-downscaling-t4/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with open(tmp, mode) as out:
                    while True:
                        buf = resp.read(chunk_bytes)
                        if not buf:
                            break
                        out.write(buf)
            if expected_size and tmp.stat().st_size != expected_size:
                raise OSError(
                    f"incomplete download: got {tmp.stat().st_size} / {expected_size} bytes"
                )
            os.replace(tmp, dst)
            return dst
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 416 and tmp.exists():  # range not satisfiable -> restart cleanly
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                wait = 5 * attempt
                print(f"Download retry {attempt}/{retries} after HTTP {exc.code}; sleeping {wait}s ...", flush=True)
                time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_err = exc
            if attempt < retries:
                wait = 5 * attempt
                print(f"Download retry {attempt}/{retries} after {exc}; sleeping {wait}s ...", flush=True)
                time.sleep(wait)
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_err}")


# ---------------------------------------------------- hourly archive parsing

def aggregate_month_tarball(
    tar_path: Path,
    spec: CropSpec,
    min_frames: int = MIN_HOUR_FRAMES,
    min_pixel_valid_frames: int = MIN_PIXEL_VALID_FRAMES,
    block: int = BLOCK_SIZE,
    min_block_valid_frac: float = MIN_BLOCK_VALID_FRAC,
    progress_every: int = 720,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream a monthly YYYYMM.tar.gz into hourly 4 km cropped radar arrays.

    Returns (Y, mask, t, n_frames):
    - Y:        (N, H, W) float32 mm/h, >= 0, invalid pixels set to 0.0 (no NaNs/fills)
    - mask:     (N, H, W) bool, True where radar pixel is valid
    - t:        (N,) datetime64[ns], UTC hour ending at T, sorted ascending
    - n_frames: (N,) uint8, number of 10-min frames averaged into each hour
    """
    crop_h, crop_w = spec.lat.shape
    raw_slices = spec.raw_slices()
    expected_sub_shape = (crop_h * block, crop_w * block)
    sums: dict[np.datetime64, np.ndarray] = {}
    counts: dict[np.datetime64, np.ndarray] = {}
    frame_counts: dict[np.datetime64, int] = {}
    t_start = time.monotonic()
    n_read = 0

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            t_kst = parse_kst_timestamp(member.name)
            if t_kst is None:
                continue
            t_hour = kst_to_utc_hour_ending(t_kst)
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_bytes = fh.read()
            rr_sub = read_rr_frame(raw_bytes, raw_slices=raw_slices)
            rr_oriented = apply_orientation(rr_sub, spec.transpose, spec.flip_y, spec.flip_x)
            if rr_oriented.shape != expected_sub_shape:
                raise ValueError(
                    f"Cropped RR shape {rr_oriented.shape} != expected {expected_sub_shape}"
                )
            rr4 = block_average(rr_oriented, block=block, min_valid_frac=min_block_valid_frac)

            valid = np.isfinite(rr4)
            if t_hour not in sums:
                sums[t_hour] = np.zeros((crop_h, crop_w), dtype=np.float64)
                counts[t_hour] = np.zeros((crop_h, crop_w), dtype=np.uint16)
                frame_counts[t_hour] = 0
            sums[t_hour][valid] += rr4[valid]
            counts[t_hour][valid] += 1
            frame_counts[t_hour] += 1
            n_read += 1
            if progress_every > 0 and (n_read % progress_every == 0):
                dt = time.monotonic() - t_start
                print(
                    f"  processed {n_read} frames ({len(sums)} UTC hours) in {dt:.1f}s "
                    f"({dt / n_read:.3f} s/frame)",
                    flush=True,
                )

    kept_hours = sorted(h for h, nf in frame_counts.items() if nf >= min_frames)
    n = len(kept_hours)
    Y = np.zeros((n, crop_h, crop_w), dtype=np.float32)
    mask = np.zeros((n, crop_h, crop_w), dtype=bool)
    n_frames = np.zeros(n, dtype=np.uint8)
    t = np.array(kept_hours, dtype="datetime64[ns]")

    for i, h in enumerate(kept_hours):
        cnt = counts[h]
        req = min(min_pixel_valid_frames, frame_counts[h])
        ok = cnt >= req
        Y[i, ok] = (sums[h][ok] / cnt[ok]).astype(np.float32)
        mask[i] = ok
        n_frames[i] = frame_counts[h]

    # Final defensive clamp: guarantee zero negative or non-finite values in Y
    Y = np.clip(np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    Y[~mask] = 0.0
    return Y, mask, t, n_frames


# -------------------------------------------------------- ERA5 interpolation

def interpolate_era5_to_points(
    era5_mmh: np.ndarray,
    era5_lat: np.ndarray,
    era5_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    clip_max: float = data.MAX_MMH,
) -> np.ndarray:
    """Bilinearly interpolate coarse (N, nlat, nlon) ERA5 mm/h onto 2D (H, W) radar lat/lon.

    Handles descending (north-to-south) ERA5 latitude automatically.
    Returns float32 array of shape (N, H, W) clipped to [0, clip_max].
    """
    arr = np.asarray(era5_mmh, dtype=np.float32)
    lat = np.asarray(era5_lat, dtype=np.float64)
    lon = np.asarray(era5_lon, dtype=np.float64)
    tlat = np.asarray(target_lat, dtype=np.float64)
    tlon = np.asarray(target_lon, dtype=np.float64)

    if arr.ndim != 3 or arr.shape[1:] != (len(lat), len(lon)):
        raise ValueError(
            f"ERA5 shape {arr.shape} does not match lat/lon ({len(lat)}, {len(lon)})"
        )
    if tlat.shape != tlon.shape or tlat.ndim != 2:
        raise ValueError(f"target lat/lon must be matching 2D arrays, got {tlat.shape}, {tlon.shape}")

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        arr = arr[:, ::-1, :]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        arr = arr[:, :, ::-1]

    # Wrap negative longitudes to 0..360 if ERA5 uses 0..360
    if lon.max() > 180.0 and tlon.min() < 0.0:
        tlon = np.where(tlon < 0.0, tlon + 360.0, tlon)

    if len(arr) == 0:
        return np.zeros((0,) + tlat.shape, dtype=np.float32)

    # Vectorize across all N hours in one RegularGridInterpolator call: values shape (nlat, nlon, N)
    vals = np.moveaxis(arr, 0, -1)
    interp = RegularGridInterpolator((lat, lon), vals, method="linear", bounds_error=True)
    pts = np.stack([tlat, tlon], axis=-1)  # (H, W, 2)
    out = interp(pts)  # (H, W, N)
    out = np.moveaxis(out, -1, 0).astype(np.float32)  # (N, H, W)
    if not np.isfinite(out).all():
        raise ValueError("Interpolated ERA5 contains NaN or Inf")
    return np.clip(out, 0.0, clip_max)


def fetch_era5_for_hours(t_utc: np.ndarray, target_lat: np.ndarray,
                         target_lon: np.ndarray) -> np.ndarray:
    """Fetch ARCO-ERA5 total_precipitation (m -> mm/h) and interpolate onto radar lat/lon."""
    import xarray as xr

    t_utc = np.asarray(t_utc, dtype="datetime64[ns]")
    if len(t_utc) == 0:
        return np.zeros((0,) + target_lat.shape, dtype=np.float32)

    ds = xr.open_zarr(ARCO_ERA5_URL, chunks=None, storage_options={"token": "anon"})
    tp = ds["total_precipitation"]

    lat_lo = float(np.nanmin(target_lat) - ERA5_PAD_DEG)
    lat_hi = float(np.nanmax(target_lat) + ERA5_PAD_DEG)
    lon_lo = float(np.nanmin(target_lon) - ERA5_PAD_DEG)
    lon_hi = float(np.nanmax(target_lon) + ERA5_PAD_DEG)

    lat_vals = tp["latitude"].values
    lat_slice = slice(lat_hi, lat_lo) if lat_vals[0] > lat_vals[-1] else slice(lat_lo, lat_hi)

    sub = tp.sel(time=t_utc, latitude=lat_slice, longitude=slice(lon_lo, lon_hi)).load()
    era5_mmh = (sub.values.astype(np.float32) * 1000.0)  # m -> mm/h
    return interpolate_era5_to_points(
        era5_mmh,
        sub["latitude"].values,
        sub["longitude"].values,
        target_lat,
        target_lon,
    )


# ----------------------------------------------------------- monthly storage

def save_month_npz(ym: str, X: np.ndarray, Y: np.ndarray, mask: np.ndarray,
                   t: np.ndarray, spec: CropSpec, n_frames: np.ndarray,
                   out_path: Path | None = None) -> Path:
    """Save one processed radar month atomically (no partial files on Colab disconnect)."""
    out_path = Path(out_path) if out_path is not None else month_path(ym)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        X=np.asarray(X, dtype=np.float32),
        Y=np.asarray(Y, dtype=np.float32),
        mask=np.asarray(mask, dtype=bool),
        t=np.asarray(t, dtype="datetime64[ns]"),
        lat=spec.lat.astype(np.float32),
        lon=spec.lon.astype(np.float32),
        n_frames=np.asarray(n_frames, dtype=np.uint8),
    )
    os.replace(tmp, out_path)
    return out_path


def load_month_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------- gate & alignment checks

def verify_month_file(path: Path, expected_size: int = CROP_SIZE,
                      max_valid_mmh: float = MAX_VALID_MMH) -> dict:
    """Validate one saved monthly radar .npz for shapes, zero fill values, and coverage."""
    d = load_month_npz(path)
    X, Y, mask, t = d["X"], d["Y"], d["mask"], d["t"]
    lat, lon = d["lat"], d["lon"]

    n = len(t)
    shape_ok = (
        X.shape == (n, expected_size, expected_size)
        and Y.shape == (n, expected_size, expected_size)
        and mask.shape == (n, expected_size, expected_size)
        and lat.shape == (expected_size, expected_size)
        and lon.shape == (expected_size, expected_size)
        and n > 0
    )
    y_finite = bool(np.isfinite(Y).all())
    x_finite = bool(np.isfinite(X).all())
    y_nonneg = bool((Y >= 0.0).all())
    x_nonneg = bool((X >= 0.0).all())
    y_no_sentinel = bool((Y <= max_valid_mmh).all())
    masked_zero = bool((Y[~mask] == 0.0).all()) if (~mask).any() else True
    monotonic_t = bool(np.all(np.diff(t.astype(np.int64)) > 0)) if n > 1 else True
    valid_frac = float(mask.mean()) if mask.size else 0.0

    ok = all([
        shape_ok, y_finite, x_finite, y_nonneg, x_nonneg,
        y_no_sentinel, masked_zero, monotonic_t, valid_frac > 0.5,
    ])
    return {
        "file": path.name,
        "ok": ok,
        "n_hours": int(n),
        "first_utc": str(t[0])[:16] if n else None,
        "last_utc": str(t[-1])[:16] if n else None,
        "valid_frac": round(valid_frac, 4),
        "y_max_mmh": float(Y.max()) if n else 0.0,
        "y_mean_valid_mmh": float(Y[mask].mean()) if mask.any() else 0.0,
        "x_mean_valid_mmh": float(X[mask].mean()) if mask.any() else 0.0,
        "zero_fill_values": bool(y_finite and y_nonneg and y_no_sentinel and masked_zero),
    }


def alignment_check_month(path: Path, target_time: np.datetime64 = ALIGN_TIME_UTC) -> dict:
    """Verify spatial alignment at 2023-07-15T00 UTC over central Korea / Chungcheong."""
    d = load_month_npz(path)
    X, Y, mask, t, lat, lon = d["X"], d["Y"], d["mask"], d["t"], d["lat"], d["lon"]
    t_ns = t.astype("datetime64[ns]")
    target_ns = np.datetime64(target_time, "ns")
    hits = np.flatnonzero(t_ns == target_ns)
    if not len(hits):
        return {"present": False, "ok": False, "target_time": str(target_ns)[:16]}

    i = int(hits[0])
    xi, yi, mi = X[i], Y[i], mask[i]
    valid_x, valid_y = xi[mi], yi[mi]
    corr = float(np.corrcoef(valid_x, valid_y)[0, 1]) if (
        valid_x.size > 1 and valid_x.std() > 0 and valid_y.std() > 0
    ) else 0.0

    wet = mi & (yi >= 1.0)
    rain_lat = float(lat[wet].mean()) if wet.any() else None
    rain_lon = float(lon[wet].mean()) if wet.any() else None
    peak_y = float(valid_y.max()) if valid_y.size else 0.0
    peak_x = float(valid_x.max()) if valid_x.size else 0.0

    ok = bool(
        wet.any()
        and peak_y >= 5.0
        and 35.5 < rain_lat < 38.0
        and 126.0 < rain_lon < 129.0
        and corr > 0.25
        and np.isfinite(yi).all()
        and (yi >= 0.0).all()
    )
    return {
        "present": True,
        "ok": ok,
        "target_time": str(target_ns)[:16],
        "index": i,
        "valid_frac": round(float(mi.mean()), 4),
        "radar_peak_mmh": round(peak_y, 3),
        "era5_peak_mmh": round(peak_x, 3),
        "rain_lat": round(rain_lat, 3) if rain_lat is not None else None,
        "rain_lon": round(rain_lon, 3) if rain_lon is not None else None,
        "corr_era5_radar": round(corr, 4),
    }


def save_alignment_figure(month_npz: Path, out_path: Path | None = None,
                          target_time: np.datetime64 = ALIGN_TIME_UTC) -> Path:
    """Save 3-panel alignment plot (ERA5, RRBF-KMA 4 km radar, valid mask) for target_time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load_month_npz(month_npz)
    X, Y, mask, t, lat, lon = d["X"], d["Y"], d["mask"], d["t"], d["lat"], d["lon"]
    hits = np.flatnonzero(t.astype("datetime64[ns]") == np.datetime64(target_time, "ns"))
    if not len(hits):
        raise ValueError(f"{target_time} not found in {month_npz}")
    i = int(hits[0])

    xi, yi, mi = X[i], Y[i], mask[i]
    y_plot = np.where(mi, yi, np.nan)
    vmax = max(12.0, float(np.nanpercentile(y_plot, 99.5)) if np.isfinite(y_plot).any() else 12.0)

    cmap = plt.get_cmap("turbo").with_extremes(bad="#d9d9d9")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

    im0 = axes[0].pcolormesh(lon, lat, xi, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax)
    axes[0].set_title(f"ERA5 on 4 km grid (max {xi.max():.1f} mm/h)")
    axes[0].set_xlabel("Longitude (E)")
    axes[0].set_ylabel("Latitude (N)")
    axes[0].plot(CENTER_LON, CENTER_LAT, "w+", ms=9, mew=1.8)
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="mm/h")

    im1 = axes[1].pcolormesh(lon, lat, y_plot, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax)
    axes[1].set_title(f"RRBF-KMA 4 km radar (max {yi[mi].max() if mi.any() else 0:.1f} mm/h)")
    axes[1].set_xlabel("Longitude (E)")
    axes[1].plot(CENTER_LON, CENTER_LAT, "w+", ms=9, mew=1.8)
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="mm/h")

    im2 = axes[2].pcolormesh(lon, lat, mi.astype(np.float32), shading="auto", cmap="YlGn", vmin=0, vmax=1)
    axes[2].set_title(f"Valid radar mask ({100.0 * mi.mean():.1f}% valid)")
    axes[2].set_xlabel("Longitude (E)")
    axes[2].plot(CENTER_LON, CENTER_LAT, "r+", ms=9, mew=1.8)
    fig.colorbar(im2, ax=axes[2], shrink=0.82)

    t_label = str(np.datetime64(target_time, "m"))
    fig.suptitle(f"T4 Radar Alignment Check — {t_label} UTC (+ marks Chungcheong {CENTER_LAT}N, {CENTER_LON}E)")

    out = Path(out_path) if out_path is not None else alignment_figure_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def verify_gate(expected_months: Iterable[str] = ALL_MONTHS,
                target_time: np.datetime64 = ALIGN_TIME_UTC) -> dict:
    """Run the full T4 Phase 1 gate verification across all expected months."""
    expected = list(expected_months)
    missing = []
    month_reports = []
    for ym in expected:
        p = month_path(ym)
        if not p.exists():
            missing.append(ym)
        else:
            month_reports.append(verify_month_file(p))

    july_path = month_path("202307")
    align = alignment_check_month(july_path, target_time) if july_path.exists() else {
        "present": False, "ok": False, "reason": "202307.npz missing"
    }

    all_months_ok = (len(missing) == 0) and all(r["ok"] for r in month_reports)
    report = {
        "expected_months": len(expected),
        "present_months": len(month_reports),
        "missing_months": missing,
        "all_months_valid": all_months_ok,
        "alignment_2023_07_15T00": align,
        "gate_passed": bool(all_months_ok and align.get("ok")),
        "months": month_reports,
    }
    return report


# =============================================== Phase 2: transforms & splits

def _xp(a):
    import torch
    return torch if torch.is_tensor(a) else np


def to_model_space(mm_h):
    """z = log1p(clip(mm_h, 0, RADAR_MAX_MMH)) / log1p(RADAR_MAX_MMH) in [0, 1]."""
    xp = _xp(mm_h)
    return xp.log1p(xp.clip(mm_h, 0.0, RADAR_MAX_MMH)) / RADAR_LOG_MAX


def from_model_space(z):
    """Inverse of radar to_model_space, clamped to >= 0 mm/h."""
    xp = _xp(z)
    return xp.clip(xp.expm1(z * RADAR_LOG_MAX), 0.0, None)


def to_diffusion_space(z):
    """[0, 1] -> [-1, 1]."""
    return 2.0 * z - 1.0


def from_diffusion_space(u):
    """[-1, 1] -> [0, 1]."""
    return (u + 1.0) / 2.0


def is_wet_masked(Y: np.ndarray, M: np.ndarray, chunk: int = 256) -> np.ndarray:
    """(N, H, W) mm/h + bool mask -> (N,) bool. Wet = >= 5% of valid pixels >= 0.1 mm/h."""
    n = len(Y)
    wet = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        yb = np.asarray(Y[i:i + chunk], dtype=np.float32)
        mb = np.asarray(M[i:i + chunk], dtype=bool)
        valid_cnt = mb.sum(axis=(-2, -1))
        wet_cnt = (mb & (yb >= data.WET_THRESH)).sum(axis=(-2, -1))
        frac = np.divide(wet_cnt, np.maximum(valid_cnt, 1), dtype=np.float64)
        wet[i:i + chunk] = (valid_cnt > 0) & (frac >= data.WET_FRAC)
    return wet


def training_subset_masked(Y: np.ndarray, M: np.ndarray, seed: int = data.SEED) -> np.ndarray:
    """All wet hours plus a random 10% of dry hours (seed 42). Sorted int64 indices."""
    wet = is_wet_masked(Y, M)
    dry_idx = np.flatnonzero(~wet)
    rng = np.random.default_rng(seed)
    k_dry = int(round(data.DRY_KEEP * len(dry_idx)))
    keep_dry = rng.choice(dry_idx, size=k_dry, replace=False) if k_dry > 0 else np.empty(0, np.int64)
    return np.sort(np.concatenate([np.flatnonzero(wet), keep_dry])).astype(np.int64)


def eval_subset_masked(Y: np.ndarray, M: np.ndarray, t: np.ndarray,
                       n_wet: int = data.N_EVAL_WET, seed: int = data.SEED) -> np.ndarray:
    """Up to 1,000 random wet hours (seed 42) plus 2023-07-13..16 flood hours if present."""
    wet_idx = np.flatnonzero(is_wet_masked(Y, M))
    rng = np.random.default_rng(seed)
    pick = rng.choice(wet_idx, size=min(n_wet, len(wet_idx)), replace=False) if len(wet_idx) else np.empty(0, np.int64)
    t_m = np.asarray(t).astype("datetime64[m]")
    flood = np.flatnonzero((t_m >= data.FLOOD_START) & (t_m <= data.FLOOD_END))
    return np.unique(np.concatenate([pick, flood])).astype(np.int64)


def build_radar_splits(in_dir: Path | None = None, out_dir: Path | None = None,
                       overwrite: bool = False) -> dict:
    """Stream monthly radar/monthly/*.npz into memory-mapped year splits under radar/splits/.

    Splits follow CLAUDE.md section 4: train=2016-2021, val=2022, test=2023.
    Never writes to T1's `data/` directory.
    """
    src_dir = Path(in_dir) if in_dir is not None else monthly_dir()
    dst_dir = Path(out_dir) if out_dir is not None else splits_dir()
    files = sorted(src_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no monthly radar .npz files in {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    if (dst_dir / "X_train.npy").exists() and not overwrite:
        raise FileExistsError(f"{dst_dir} already has radar splits; pass --overwrite")

    # Pass 1: inspect timestamps & shapes without holding all arrays in RAM
    grid_hw = None
    split_records: dict[str, list[tuple[np.int64, Path, int]]] = {s: [] for s in data.SPLITS}
    year_to_split = {y: s for s, yrs in data.SPLIT_YEARS.items() for y in yrs}

    for f in files:
        with np.load(f, allow_pickle=False) as z:
            t_arr = z["t"].astype("datetime64[ns]")
            hw = tuple(z["Y"].shape[1:])
        if grid_hw is None:
            grid_hw = hw
        elif hw != grid_hw:
            raise ValueError(f"{f.name}: grid shape {hw} != {grid_hw}")
        years = t_arr.astype("datetime64[Y]").astype(int) + 1970
        t_i64 = t_arr.astype(np.int64)
        for local_i, (yr, ti) in enumerate(zip(years, t_i64)):
            sp = year_to_split.get(int(yr))
            if sp is not None:
                split_records[sp].append((ti, f, local_i))

    report: dict[str, dict] = {}
    for sp in data.SPLITS:
        recs = sorted(split_records[sp], key=lambda r: (r[0], r[1].name, r[2]))
        # Deduplicate exact timestamps (e.g. boundary hour present in two files)
        dedup: list[tuple[np.int64, Path, int]] = []
        last_t = None
        for r in recs:
            if r[0] != last_t:
                dedup.append(r)
                last_t = r[0]

        n = len(dedup)
        h, w = grid_hw
        x_mm = np.lib.format.open_memmap(dst_dir / f"X_{sp}.npy", mode="w+", dtype=np.float32, shape=(n, h, w))
        y_mm = np.lib.format.open_memmap(dst_dir / f"Y_{sp}.npy", mode="w+", dtype=np.float32, shape=(n, h, w))
        m_mm = np.lib.format.open_memmap(dst_dir / f"M_{sp}.npy", mode="w+", dtype=bool, shape=(n, h, w))
        t_out = np.array([r[0] for r in dedup], dtype=np.int64).view("datetime64[ns]")

        # Group target row positions by source file so each .npz is opened only once
        by_file: dict[Path, list[tuple[int, int]]] = {}
        for out_i, (_, fpath, local_i) in enumerate(dedup):
            by_file.setdefault(fpath, []).append((out_i, local_i))

        for fpath, pairs in by_file.items():
            out_idx = np.array([p[0] for p in pairs], dtype=np.int64)
            loc_idx = np.array([p[1] for p in pairs], dtype=np.int64)
            with np.load(fpath, allow_pickle=False) as z:
                x_mm[out_idx] = np.clip(z["X"][loc_idx].astype(np.float32), 0.0, data.MAX_MMH)
                y_sub = np.clip(np.nan_to_num(z["Y"][loc_idx].astype(np.float32), nan=0.0), 0.0, None)
                m_sub = z["mask"][loc_idx].astype(bool)
                y_sub[~m_sub] = 0.0
                y_mm[out_idx] = y_sub
                m_mm[out_idx] = m_sub

        x_mm.flush()
        y_mm.flush()
        m_mm.flush()
        np.save(dst_dir / f"t_{sp}.npy", t_out)

        wet = is_wet_masked(y_mm, m_mm)
        eidx = eval_subset_masked(y_mm, m_mm, t_out)
        np.save(dst_dir / f"eval_idx_{sp}.npy", eidx)

        valid_sum = 0
        y_sum, x_sum = 0.0, 0.0
        for i in range(0, n, 256):
            mb = np.asarray(m_mm[i:i + 256], dtype=bool)
            valid_sum += int(mb.sum())
            y_sum += float(np.asarray(y_mm[i:i + 256], dtype=np.float64)[mb].sum())
            x_sum += float(np.asarray(x_mm[i:i + 256], dtype=np.float64)[mb].sum())

        info = {
            "n_hours": int(n),
            "n_wet": int(wet.sum()),
            "n_eval": int(len(eidx)),
            "grid": [int(h), int(w)],
            "valid_frac": round(valid_sum / max(1, n * h * w), 4) if n else 0.0,
            "first_utc": str(t_out[0])[:16] if n else None,
            "last_utc": str(t_out[-1])[:16] if n else None,
            "mean_era5": round(x_sum / max(1, valid_sum), 4) if n else None,
            "mean_radar": round(y_sum / max(1, valid_sum), 4) if n else None,
        }
        if sp == "train":
            idx = training_subset_masked(y_mm, m_mm)
            np.save(dst_dir / "idx_train.npy", idx)
            info["n_train_subset"] = int(len(idx))
        report[sp] = info
        del x_mm, y_mm, m_mm

    return report


def load_radar_split(split: str, allow_test: bool = False):
    """Return (X, Y, M, t) for radar split; X, Y, M memory-mapped. Test locked until Day 7."""
    if split not in data.SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("Radar test split (2023) is locked until Day 7 (CLAUDE.md section 4).")
    X = np.load(split_file("X", split), mmap_mode="r")
    Y = np.load(split_file("Y", split), mmap_mode="r")
    M = np.load(split_file("M", split), mmap_mode="r")
    t = np.load(split_file("t", split))
    return X, Y, M, t


class RadarDataset:
    """PyTorch Dataset yielding (x, y, mask) in radar model space, each (1, H, W) float32."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, M: np.ndarray, indices=None):
        self.X, self.Y, self.M = X, Y, M
        self.indices = np.arange(len(X)) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        import torch

        j = int(self.indices[i])
        x = to_model_space(np.asarray(self.X[j], dtype=np.float32))
        y = to_model_space(np.asarray(self.Y[j], dtype=np.float32))
        m = np.asarray(self.M[j], dtype=np.float32)
        return (
            torch.from_numpy(x)[None],
            torch.from_numpy(y)[None],
            torch.from_numpy(m)[None],
        )


# =================================================== Phase 2: masked metrics

CSI_THRESHOLDS = (1.0, 5.0, 10.0)


def _check_masked(pred, truth, mask):
    if pred.ndim != 4 or truth.ndim != 3 or mask.ndim != 3:
        raise ValueError(
            f"expected pred (N, M, H, W), truth (N, H, W), mask (N, H, W); "
            f"got {pred.shape}, {truth.shape}, {mask.shape}"
        )
    if pred.shape[0] != truth.shape[0] or pred.shape[2:] != truth.shape[1:] or mask.shape != truth.shape:
        raise ValueError(f"mismatched shapes: pred {pred.shape}, truth {truth.shape}, mask {mask.shape}")


def masked_summary(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                   chunk: int = 64) -> dict[str, float]:
    """Chunked masked metrics (rmse, mae, bias, crps, csi_1/5/10) over valid pixels only."""
    _check_masked(pred, truth, mask)
    n, m = pred.shape[0], pred.shape[1]
    n_valid = 0
    se_sum = 0.0
    ae_sum = 0.0
    bias_sum = 0.0
    crps_sum = 0.0
    hits = {th: 0 for th in CSI_THRESHOLDS}
    denom = {th: 0 for th in CSI_THRESHOLDS}
    k_vec = np.arange(1, m + 1, dtype=np.float64).reshape(1, m, 1, 1)

    for i in range(0, n, chunk):
        pb = np.clip(np.asarray(pred[i:i + chunk], dtype=np.float32), 0.0, None)
        yb = np.asarray(truth[i:i + chunk], dtype=np.float32)
        mb = np.asarray(mask[i:i + chunk], dtype=bool)
        nv = int(mb.sum())
        if nv == 0:
            continue
        n_valid += nv

        pmean = pb.mean(axis=1)
        diff = (pmean - yb)[mb].astype(np.float64)
        se_sum += float(np.dot(diff, diff))
        ae_sum += float(np.abs(diff).sum())
        bias_sum += float(diff.sum())

        skill = np.abs(pb - yb[:, None]).mean(axis=1)
        if m == 1:
            crps_map = skill
        else:
            xs = np.sort(pb, axis=1)
            pair_sum = 2.0 * ((2.0 * k_vec - m - 1.0) * xs).sum(axis=1)
            crps_map = skill - pair_sum / (2.0 * m * (m - 1.0))
        crps_sum += float(crps_map[mb].sum(dtype=np.float64))

        pm_v, y_v = pmean[mb], yb[mb]
        for th in CSI_THRESHOLDS:
            pe, oe = pm_v >= th, y_v >= th
            h_cnt = int(np.sum(pe & oe))
            hits[th] += h_cnt
            denom[th] += h_cnt + int(np.sum(~pe & oe)) + int(np.sum(pe & ~oe))

    if n_valid == 0:
        out = {k: float("nan") for k in ("rmse", "mae", "bias", "crps")}
        for th in CSI_THRESHOLDS:
            out[f"csi_{int(th)}"] = float("nan")
        return out

    out = {
        "rmse": float(math.sqrt(se_sum / n_valid)),
        "mae": float(ae_sum / n_valid),
        "bias": float(bias_sum / n_valid),
        "crps": float(crps_sum / n_valid),
    }
    for th in CSI_THRESHOLDS:
        out[f"csi_{int(th)}"] = float(hits[th] / denom[th]) if denom[th] else float("nan")
    return out


def masked_crps(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray, chunk: int = 64) -> float:
    return masked_summary(pred, truth, mask, chunk=chunk)["crps"]


def masked_mae(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray, chunk: int = 64) -> float:
    return masked_summary(pred, truth, mask, chunk=chunk)["mae"]


def masked_rank_hist(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                     seed: int = 42, chunk: int = 64) -> np.ndarray:
    """Rank histogram over valid pixels only (length M + 1, sums to 1)."""
    _check_masked(pred, truth, mask)
    n, m = pred.shape[0], pred.shape[1]
    rng = np.random.default_rng(seed)
    counts = np.zeros(m + 1, dtype=np.int64)
    for i in range(0, n, chunk):
        pb = np.clip(np.asarray(pred[i:i + chunk], dtype=np.float32), 0.0, None)
        yb = np.asarray(truth[i:i + chunk], dtype=np.float32)
        mb = np.asarray(mask[i:i + chunk], dtype=bool)
        if not mb.any():
            continue
        below = (pb < yb[:, None]).sum(axis=1)[mb]
        ties = (pb == yb[:, None]).sum(axis=1)[mb]
        rank = below + np.floor(rng.random(below.shape) * (ties + 1)).astype(np.int64)
        counts += np.bincount(rank, minlength=m + 1)
    total = counts.sum()
    return (counts / total).astype(np.float64) if total > 0 else np.full(m + 1, np.nan)


def masked_power_spectrum(fields: np.ndarray, mask: np.ndarray, chunk: int = 64):
    """Radially averaged 2D power spectrum of masked square fields (invalid pixels zeroed)."""
    n_hrs, h, w = fields.shape
    if h != w:
        raise ValueError(f"power spectrum requires square grid, got {(h, w)}")
    power_acc = np.zeros((h, w), dtype=np.float64)
    for i in range(0, n_hrs, chunk):
        fb = np.where(np.asarray(mask[i:i + chunk], dtype=bool),
                      np.asarray(fields[i:i + chunk], dtype=np.float64), 0.0)
        power_acc += (np.abs(np.fft.fft2(fb)) ** 2).sum(axis=0)
    power = (power_acc / max(1, n_hrs)) / (h ** 4)
    k = np.fft.fftfreq(h) * h
    kr = np.rint(np.hypot(*np.meshgrid(k, k, indexing="ij"))).astype(int)
    wavenumber = np.arange(1, h // 2 + 1)
    radial = np.array([power[kr == wv].mean() for wv in wavenumber])
    return wavenumber, radial


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True, cwd=paths.REPO, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _json_clean(x):
    if isinstance(x, dict):
        return {k: _json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_json_clean(v) for v in x]
    v = float(x)
    return None if math.isnan(v) else v


def compute_radar_metrics(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                          model: str, split: str, checkpoint: str | None = None) -> dict:
    """Compute masked radar metrics JSON matching the CLAUDE.md section 4 schema."""
    _check_masked(pred, truth, mask)
    mask_b = np.asarray(mask, dtype=bool)
    wet = is_wet_masked(truth, mask_b)
    k, p_pred = masked_power_spectrum(np.clip(pred[:, 0], 0.0, None), mask_b)
    _, p_true = masked_power_spectrum(truth, mask_b)
    m = int(pred.shape[1])
    return {
        "model": model,
        "split": split,
        "n_hours": int(len(truth)),
        "n_wet_hours": int(wet.sum()),
        "n_members": m,
        "valid_pixel_frac": round(float(mask_b.mean()), 4) if mask_b.size else 0.0,
        "checkpoint": checkpoint,
        "git_commit": _git_commit(),
        "all": _json_clean(masked_summary(pred, truth, mask_b)),
        "wet": _json_clean(masked_summary(pred[wet], truth[wet], mask_b[wet])) if wet.any() else None,
        "spectrum": {
            "wavenumber": k.tolist(),
            "power_pred": _json_clean(p_pred),
            "power_true": _json_clean(p_true),
        },
        "rank_hist": _json_clean(masked_rank_hist(pred, truth, mask_b)) if m > 1 else [],
    }
