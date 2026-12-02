"""Static terrain channels (elevation + land-sea mask) for T5 ablation (CLAUDE.md section 8).

Owner: T5.

Reads ARCO-ERA5 `geopotential_at_surface` (divided by 9.81 -> meters) and `land_sea_mask`,
bilinearly interpolates both onto the frozen 64 x 64 Korea grid (south to north), normalizes
to [0, 1], and saves them to MyDrive/aml/static/{elev,lsm}.npy.

Importing this module never touches Google Drive or the network.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch

from aml import data, paths

ARCO_ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
GRAVITY = 9.81
REF_TIME = "2020-01-01T00:00"
PAD_DEG = 0.75  # padding around the Korea box so bilinear interpolation has no edge NaNs


def elev_path() -> Path:
    return paths.static_dir() / "elev.npy"


def lsm_path() -> Path:
    return paths.static_dir() / "lsm.npy"


def interpolate_to_grid(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a 2D (lat, lon) field onto the frozen 64 x 64 Korea grid.

    Handles north-to-south (descending) ERA5 latitude automatically. Returns float32 (64, 64),
    south to north, west to east.
    """
    arr = np.asarray(field, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if arr.shape != (len(lat), len(lon)):
        raise ValueError(f"field shape {arr.shape} does not match lat/lon ({len(lat)}, {len(lon)})")
    if lat[0] > lat[-1]:
        lat, arr = lat[::-1], arr[::-1, :]
    if lon[0] > lon[-1]:
        lon, arr = lon[::-1], arr[:, ::-1]

    interp = RegularGridInterpolator((lat, lon), arr, method="linear", bounds_error=True)
    glat, glon = np.meshgrid(data.GRID_LAT, data.GRID_LON, indexing="ij")
    out = interp(np.stack([glat, glon], axis=-1)).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("interpolated static field contains NaN or Inf")
    return out


def normalize_terrain(geopotential: np.ndarray, lsm: np.ndarray,
                      lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert geopotential -> elevation (m), interpolate to 64 x 64, and normalize to [0, 1].

    Negative elevation artifacts over ocean are clamped to 0 before dividing by the domain max.
    Land-sea mask is already in [0, 1] and clamped to [0, 1] after bilinear interpolation.
    """
    elev_m = np.clip(np.asarray(geopotential, dtype=np.float64) / GRAVITY, 0.0, None)
    elev_grid = interpolate_to_grid(elev_m, lat, lon)
    max_elev = float(elev_grid.max())
    elev_norm = (elev_grid / max_elev).astype(np.float32) if max_elev > 0.0 else np.zeros_like(elev_grid)

    lsm_grid = np.clip(interpolate_to_grid(lsm, lat, lon), 0.0, 1.0).astype(np.float32)
    return elev_norm, lsm_grid


def _crop_box(da):
    """Select a padded Korea box from an xarray DataArray, handling descending latitude."""
    if "time" in da.dims:
        da = da.sel(time=REF_TIME, method="nearest")
    lat_vals = da["latitude"].values
    lat_lo, lat_hi = float(data.GRID_LAT[0] - PAD_DEG), float(data.GRID_LAT[-1] + PAD_DEG)
    lon_lo, lon_hi = float(data.GRID_LON[0] - PAD_DEG), float(data.GRID_LON[-1] + PAD_DEG)
    lat_slice = slice(lat_hi, lat_lo) if lat_vals[0] > lat_vals[-1] else slice(lat_lo, lat_hi)
    return da.sel(latitude=lat_slice, longitude=slice(lon_lo, lon_hi))


def extract_from_arco(out_dir: Path | None = None, overwrite: bool = False) -> dict:
    """Download geopotential_at_surface & land_sea_mask from ARCO-ERA5 and write static/*.npy."""
    import xarray as xr

    out_dir = Path(out_dir) if out_dir is not None else paths.static_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ep, lp = out_dir / "elev.npy", out_dir / "lsm.npy"
    if (ep.exists() or lp.exists()) and not overwrite:
        raise FileExistsError(f"{out_dir} already has static files; pass --overwrite")

    ds = xr.open_zarr(ARCO_ERA5_URL, chunks=None, storage_options={"token": "anon"})
    geo_da = _crop_box(ds["geopotential_at_surface"]).load()
    lsm_da = _crop_box(ds["land_sea_mask"]).load()

    lat = geo_da["latitude"].values
    lon = geo_da["longitude"].values
    raw_elev_m = geo_da.values.astype(np.float64) / GRAVITY
    elev, lsm = normalize_terrain(geo_da.values, lsm_da.values, lat, lon)

    np.save(ep, elev)
    np.save(lp, lsm)

    # Orientation sanity check: Korea has higher terrain in the east and more land in the north.
    east_elev = float(elev[:, data.GRID_LON >= 127.5].mean())
    west_elev = float(elev[:, data.GRID_LON < 126.5].mean())
    north_lsm = float(lsm[data.GRID_LAT >= 36.2, :].mean())
    south_lsm = float(lsm[data.GRID_LAT < 36.2, :].mean())
    report = {
        "elev_path": str(ep),
        "lsm_path": str(lp),
        "shape": list(elev.shape),
        "raw_elev_min_m": float(raw_elev_m.min()),
        "raw_elev_max_m": float(raw_elev_m.max()),
        "elev_norm_mean": float(elev.mean()),
        "lsm_land_frac": float((lsm >= 0.5).mean()),
        "east_elev_gt_west": east_elev > west_elev,
        "north_lsm_gt_south": north_lsm > south_lsm,
    }
    return report


def load_static() -> np.ndarray:
    """Load static/{elev,lsm}.npy -> (2, 64, 64) float32 array in [0, 1]."""
    ep, lp = elev_path(), lsm_path()
    if not ep.exists() or not lp.exists():
        raise FileNotFoundError(
            f"Missing static terrain files ({ep}, {lp}). "
            "Run `PYTHONPATH=src python scripts/extract_terrain.py` first."
        )
    elev = np.load(ep).astype(np.float32)
    lsm = np.load(lp).astype(np.float32)
    if elev.shape != (64, 64) or lsm.shape != (64, 64):
        raise ValueError(f"Expected (64, 64) static arrays, got elev={elev.shape}, lsm={lsm.shape}")
    stacked = np.stack([elev, lsm], axis=0)
    if not np.isfinite(stacked).all():
        raise ValueError("Static terrain arrays contain NaN or Inf")
    return stacked


class TerrainDataset(torch.utils.data.Dataset):
    """Wraps DownscalingDataset and appends static (elev, lsm) channels -> x of shape (3, 64, 64)."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, static: np.ndarray, indices=None):
        self.base = data.DownscalingDataset(X, Y, indices)
        s = np.asarray(static, dtype=np.float32)
        if s.shape != (2, 64, 64):
            raise ValueError(f"expected static shape (2, 64, 64), got {s.shape}")
        self.static = torch.from_numpy(s.copy())

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return torch.cat([x, self.static], dim=0), y
