"""CPU unit and integration tests for T4 Phase 1 radar extraction. No GPU, no Drive, no network."""
from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file
import torch

from aml import metrics, paths, radar, radar_train

_spec_re = importlib.util.spec_from_file_location("radar_extract", paths.REPO / "scripts" / "radar_extract.py")
radar_extract = importlib.util.module_from_spec(_spec_re)
_spec_re.loader.exec_module(radar_extract)


def _write_nc3_bytes(arrays: dict[str, tuple[np.ndarray, dict]]) -> bytes:
    """Create an in-memory NetCDF3 file with optional attributes (_FillValue, scale_factor)."""
    buf = io.BytesIO()
    with netcdf_file(buf, mode="w") as f:
        created_dims: dict[str, int] = {}
        for name, (arr, attrs) in arrays.items():
            dims = []
            for axis, size in enumerate(arr.shape):
                dname = f"d{axis}_{size}"
                if dname not in created_dims:
                    f.createDimension(dname, size)
                    created_dims[dname] = size
                dims.append(dname)
            var = f.createVariable(name, arr.dtype.char, tuple(dims))
            var[:] = arr
            for k, v in attrs.items():
                setattr(var, k, v)
        f.flush()
        return buf.getvalue()


def _synthetic_lcc_grid(ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic mildly curved LCC-like lat/lon grid centered on Chungcheong (36.5 N, 127.5 E)."""
    y = np.linspace(-2.4, 2.4, ny, dtype=np.float64)
    x = np.linspace(-2.9, 2.9, nx, dtype=np.float64)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    lat = 36.5 + yy - 0.015 * (xx ** 2)
    lon = 127.5 + xx + 0.02 * yy * xx
    return lat, lon


def test_months_and_paths_isolated_from_data(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    assert len(radar.ALL_MONTHS) == 32
    assert radar.ALL_MONTHS[0] == "201606" and radar.ALL_MONTHS[-1] == "202309"
    assert radar.radar_dir() == tmp_path / "radar"
    assert radar.month_path("202307") == tmp_path / "radar" / "monthly" / "202307.npz"
    assert radar.alignment_figure_path() == tmp_path / "figures" / "t4_radar_alignment.png"
    assert radar_extract.parse_months_arg(["202307"]) == ["202307"]
    assert radar_extract.parse_months_arg(["202306,202307", "202307"]) == ["202306", "202307"]
    assert radar_extract.parse_months_arg(None) == list(radar.ALL_MONTHS)
    with pytest.raises(ValueError):
        radar_extract.parse_months_arg(["2023-07"])


def test_kst_to_utc_hour_ending_and_filename_parsing():
    # Six 10-minute KST frames 08:10..09:00 on 2023-07-15 map to UTC hour ending 2023-07-15T00:00
    expected = np.datetime64("2023-07-15T00:00", "ns")
    for kst_str in (
        "202307/15/Radar_Gauge_RRBF_202307150810.nc",
        "202307/15/Radar_Gauge_RRBF_202307150820.nc",
        "202307/15/Radar_Gauge_RRBF_202307150830.nc",
        "202307/15/Radar_Gauge_RRBF_202307150840.nc",
        "202307/15/Radar_Gauge_RRBF_202307150850.nc",
        "202307/15/Radar_Gauge_RRBF_202307150900.nc",
    ):
        ts = radar.parse_kst_timestamp(kst_str)
        assert ts is not None
        assert radar.kst_to_utc_hour_ending(ts) == expected

    # Next 10-min frame (09:10 KST = 00:10 UTC) belongs to hour ending 2023-07-15T01:00 UTC
    ts_next = radar.parse_kst_timestamp("Radar_Gauge_RRBF_202307150910.nc")
    assert radar.kst_to_utc_hour_ending(ts_next) == np.datetime64("2023-07-15T01:00", "ns")
    assert radar.parse_kst_timestamp("README.txt") is None


def test_fill_masking_decode_and_block_average():
    raw = np.array([[0, 125, -30000, 9999]], dtype=np.int16)
    decoded = radar._decode_raw_array(raw, fill_val=-30000, missing_val=None, scale_factor=0.1, add_offset=None)
    assert decoded[0, 0] == pytest.approx(0.0)
    assert decoded[0, 1] == pytest.approx(12.5)
    assert np.isnan(decoded[0, 2])
    cleaned = radar.mask_radar_fill_values(decoded)
    assert np.isnan(cleaned[0, 2]) and np.isnan(cleaned[0, 3])  # 999.9 > MAX_VALID_MMH

    # Upstream RRBF-KMA double-packing: _FillValue=-999, scale_factor=0.1, raw -9900 & 11490 (= 114.9 mm/h)
    rrbf_raw = np.array([[0, 10, 11490, -9900]], dtype=np.int16)
    rrbf_dec = radar._decode_raw_array(
        rrbf_raw, fill_val=-999, missing_val=None, scale_factor=0.1, add_offset=None,
        fix_rrbf_double_pack=True,
    )
    assert rrbf_dec[0, 0] == pytest.approx(0.0)
    assert rrbf_dec[0, 1] == pytest.approx(0.1)
    assert rrbf_dec[0, 2] == pytest.approx(114.9)
    assert np.isnan(rrbf_dec[0, 3])

    # 17 x 17 array trims to 16 x 16 -> 2 x 2 blocks of 8 x 8
    grid = np.full((17, 17), 4.0, dtype=np.float32)
    grid[:8, :8] = np.nan  # all invalid -> NaN cell
    grid[:8, 8:16] = 10.0
    grid[0:2, 8:16] = np.nan  # 48 / 64 valid (>= 0.5) -> still 10.0
    grid[8:16, :8] = 6.0
    grid[8:13, :8] = np.nan  # only 24 / 64 valid (< 0.5) -> NaN cell

    out = radar.block_average(grid, block=8, min_valid_frac=0.5)
    assert out.shape == (2, 2) and out.dtype == np.float32
    assert np.isnan(out[0, 0])
    assert out[0, 1] == pytest.approx(10.0)
    assert np.isnan(out[1, 0])
    assert out[1, 1] == pytest.approx(4.0)


def test_orient_crop_and_fast_slice_matches_full_coarsen(tmp_path):
    lat, lon = _synthetic_lcc_grid(257, 209)  # -> 4km shape (32, 26)
    # Test north-to-south AND transposed inputs
    lat_bad = lat[::-1, :].T
    lon_bad = lon[::-1, :].T

    spec = radar.build_crop_spec(lat_bad, lon_bad, crop_size=16, block=8)
    assert spec.transpose is True and spec.flip_y is True
    assert spec.grid4_shape == (32, 26)
    assert spec.lat.shape == (16, 16) and spec.lon.shape == (16, 16)
    # Center of crop should be near Chungcheong (36.5 N, 127.5 E)
    assert abs(float(spec.lat[8, 8]) - 36.5) < 0.35
    assert abs(float(spec.lon[8, 8]) - 127.5) < 0.35

    # Round-trip save / load CropSpec
    sp = radar.save_crop_spec(spec, tmp_path / "grid.npz")
    spec2 = radar.load_crop_spec(sp)
    assert spec2.y0 == spec.y0 and spec2.x0 == spec.x0 and spec2.transpose == spec.transpose
    np.testing.assert_allclose(spec2.lat, spec.lat)
    np.testing.assert_allclose(spec2.lon, spec.lon)

    # Verify fast slice-then-coarsen AND raw_slices() match full-grid coarsen-then-crop bit-for-bit
    rng = np.random.default_rng(7)
    rr_bad = rng.uniform(0.0, 25.0, size=lat_bad.shape).astype(np.float32)
    rr_bad[10:25, 10:25] = -999.0  # fill values

    fast = radar.crop_and_coarsen_frame(rr_bad, spec, block=8)
    rs, cs = spec.raw_slices()
    raw_sliced = radar.apply_orientation(rr_bad[rs, cs], spec.transpose, spec.flip_y, spec.flip_x)
    fast_raw = radar.block_average(radar.mask_radar_fill_values(raw_sliced), block=8)
    oriented = radar.apply_orientation(rr_bad, spec.transpose, spec.flip_y, spec.flip_x)
    full = radar.block_average(radar.mask_radar_fill_values(oriented), block=8)
    expected = full[spec.y0:spec.y1, spec.x0:spec.x1]
    np.testing.assert_allclose(fast, expected, rtol=0, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(fast_raw, expected, rtol=0, atol=1e-6, equal_nan=True)


def test_raw_slices_all_eight_orientations():
    rng = np.random.default_rng(123)
    base = rng.uniform(0, 10, size=(32, 40)).astype(np.float32)
    for transpose in (False, True):
        for flip_y in (False, True):
            for flip_x in (False, True):
                oriented = radar.apply_orientation(base, transpose, flip_y, flip_x)
                spec = radar.CropSpec(
                    native_shape=oriented.shape,
                    grid4_shape=(oriented.shape[0] // 8, oriented.shape[1] // 8),
                    y0=1, y1=3, x0=1, x1=3,
                    transpose=transpose, flip_y=flip_y, flip_x=flip_x,
                    lat=np.zeros((2, 2), np.float32), lon=np.zeros((2, 2), np.float32),
                )
                rs, cs = spec.raw_slices()
                got = radar.apply_orientation(base[rs, cs], transpose, flip_y, flip_x)
                want = oriented[spec.native_y_slice, spec.native_x_slice]
                np.testing.assert_array_equal(got, want)


def test_interpolate_era5_to_points_curved_grid():
    era5_lat_asc = np.arange(32.0, 41.0, 0.25)
    era5_lon = np.arange(123.0, 132.5, 0.25)
    glat, glon = np.meshgrid(era5_lat_asc, era5_lon, indexing="ij")
    # Linear field across 2 hours -> bilinear interpolation is exact
    f0 = 1.5 * (glat - 32.0) + 0.5 * (glon - 123.0)
    f1 = 2.0 * (glat - 32.0) + 1.0 * (glon - 123.0)
    era5_asc = np.stack([f0, f1], axis=0).astype(np.float32)

    tlat, tlon = _synthetic_lcc_grid(32, 32)
    out_asc = radar.interpolate_era5_to_points(era5_asc, era5_lat_asc, era5_lon, tlat, tlon)
    out_desc = radar.interpolate_era5_to_points(
        era5_asc[:, ::-1, :], era5_lat_asc[::-1], era5_lon, tlat, tlon
    )
    expected = np.stack([
        1.5 * (tlat - 32.0) + 0.5 * (tlon - 123.0),
        2.0 * (tlat - 32.0) + 1.0 * (tlon - 123.0),
    ], axis=0).astype(np.float32)

    assert out_asc.shape == (2, 32, 32) and out_asc.dtype == np.float32
    np.testing.assert_allclose(out_asc, expected, atol=1e-4)
    np.testing.assert_allclose(out_desc, expected, atol=1e-4)


def test_find_grid_filename():
    catalog = {
        "202307.tar.gz": {"url": "u1", "size": 100},
        "README.txt": {"url": "u2", "size": 10},
        "missing_periods.csv": {"url": "u3", "size": 10},
        "RRBF_KMA_grid_latlon.nc": {"url": "u4", "size": 50},
    }
    assert radar.find_grid_filename(catalog) == "RRBF_KMA_grid_latlon.nc"


def test_end_to_end_extract_delete_resume_alignment_and_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))

    # Build a synthetic native grid (1025 x 1025 -> 8x8 -> 128 x 128 exactly)
    native_lat, native_lon = _synthetic_lcc_grid(1025, 1025)
    grid_nc = tmp_path / "grid_latlon.nc"
    grid_nc.write_bytes(_write_nc3_bytes({
        "lat": (native_lat.astype(np.float32), {}),
        "lon": (native_lon.astype(np.float32), {}),
    }))

    spec = radar_extract.ensure_crop_spec(grid_file=grid_nc)
    assert spec.lat.shape == (128, 128) and radar.grid_cache_path().exists()

    # Build a synthetic 202307.tar.gz with:
    # - 1 orphan frame for 2023-07-14T23:00 UTC (must be dropped because < 6 frames)
    # - 6 complete frames for 2023-07-15T00:00 UTC (08:10..09:00 KST) with storm over Chungcheong
    #   and -30000 (_FillValue) in the corner outside radar range
    dist2 = (native_lat - 36.6) ** 2 + (native_lon - 127.6) ** 2
    storm = (20.0 * np.exp(-dist2 / (2.0 * 0.6 ** 2))).astype(np.float32)

    tar_src = tmp_path / "source_202307.tar.gz"
    frame_times = [
        ("202307/15/Radar_Gauge_RRBF_202307150800.nc", 0.5),  # orphan -> 2023-07-14T23:00 UTC
        ("202307/15/Radar_Gauge_RRBF_202307150810.nc", 0.8),
        ("202307/15/Radar_Gauge_RRBF_202307150820.nc", 0.9),
        ("202307/15/Radar_Gauge_RRBF_202307150830.nc", 1.0),
        ("202307/15/Radar_Gauge_RRBF_202307150840.nc", 1.0),
        ("202307/15/Radar_Gauge_RRBF_202307150850.nc", 1.1),
        ("202307/15/Radar_Gauge_RRBF_202307150900.nc", 1.2),
    ]
    with tarfile.open(tar_src, "w:gz") as tf:
        for member_name, mult in frame_times:
            # Mirror exact upstream RRBF-KMA double-packing: _FillValue=-999, scale_factor=0.1,
            # actual raw values x100 (-9900 for no-data, multiples of 10 for 0.1 mm/h steps).
            rr_i16 = (np.round((storm * mult) * 10.0) * 10.0).astype(np.int16)
            rr_i16[:64, :64] = -9900  # fill values outside radar range
            nc_bytes = _write_nc3_bytes({
                "RR": (rr_i16, {"_FillValue": np.int16(-999), "scale_factor": np.float64(0.1)}),
            })
            info = tarfile.TarInfo(name=member_name)
            info.size = len(nc_bytes)
            tf.addfile(info, io.BytesIO(nc_bytes))

    # Mock downloader copies tar_src into work_dir so we verify immediate deletion
    downloads = []

    def fake_download(url: str, dst: Path, **_kw) -> Path:
        downloads.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(url).read_bytes())
        return dst

    monkeypatch.setattr(radar, "download_file", fake_download)

    # Mock ERA5 fetcher returning a smooth correlated field on the 128 x 128 radar grid
    def fake_era5(t_utc, tlat, tlon):
        d2 = (tlat - 36.55) ** 2 + (tlon - 127.55) ** 2
        field = (12.0 * np.exp(-d2 / (2.0 * 0.9 ** 2))).astype(np.float32)
        return np.repeat(field[None, :, :], len(t_utc), axis=0)

    work_dir = tmp_path / "work"
    catalog = {"202307.tar.gz": {"url": str(tar_src), "size": tar_src.stat().st_size}}

    res1 = radar_extract.extract_month(
        "202307", spec, catalog, work_dir, era5_fetcher=fake_era5
    )
    assert res1["skipped"] is False and res1["verify"]["ok"] is True
    assert not (work_dir / "202307.tar.gz").exists()  # raw archive deleted immediately!
    assert not paths.data_dir().exists()  # never writes to T1's data/ directory!

    # Verify saved monthly contents
    saved = radar.load_month_npz(radar.month_path("202307"))
    assert saved["Y"].shape == (1, 128, 128) and saved["X"].shape == (1, 128, 128)
    assert saved["t"][0] == np.datetime64("2023-07-15T00:00", "ns")
    assert int(saved["n_frames"][0]) == 6
    assert np.isfinite(saved["Y"]).all() and float(saved["Y"].min()) >= 0.0
    assert saved["mask"][0, :8, :8].sum() == 0  # corner fill values masked out
    assert float(saved["Y"][0, :8, :8].max()) == 0.0  # masked pixels zeroed in Y
    assert saved["mask"][0, 64, 64]  # Chungcheong center valid
    assert float(saved["Y"][0].max()) == pytest.approx(20.0, abs=0.5)

    # Resumability: second call skips without re-downloading
    assert len(downloads) == 1
    res2 = radar_extract.extract_month(
        "202307", spec, catalog, work_dir, era5_fetcher=fake_era5
    )
    assert res2["skipped"] is True and len(downloads) == 1

    # Alignment check & figure
    align = radar.alignment_check_month(radar.month_path("202307"))
    assert align["ok"] is True and align["corr_era5_radar"] > 0.8
    fig = radar.save_alignment_figure(radar.month_path("202307"))
    assert fig.exists() and fig.stat().st_size > 5_000

    # Gate verification: passes when all expected months exist, fails when missing any
    g_ok = radar.verify_gate(expected_months=["202307"])
    assert g_ok["gate_passed"] is True
    g_miss = radar.verify_gate(expected_months=["202307", "202308"])
    assert g_miss["gate_passed"] is False and g_miss["missing_months"] == ["202308"]

    # Multi-month prefetch pipeline skips already-saved 202307 and extracts 202308 + 202309
    catalog["202308.tar.gz"] = catalog["202307.tar.gz"]
    catalog["202309.tar.gz"] = catalog["202307.tar.gz"]
    multi = radar_extract.extract_months(
        ["202307", "202308", "202309"], spec, catalog, work_dir,
        prefetch=True, era5_fetcher=fake_era5,
    )
    assert [r["skipped"] for r in multi] == [True, False, False]
    assert not list(work_dir.glob("*.tar.gz"))  # all raw archives cleaned up
    assert radar.verify_gate(expected_months=["202307", "202308", "202309"])["gate_passed"] is True


# ----------------------------------------------------------- Phase 2 tests

def test_radar_transforms_and_masked_metrics_parity():
    vals = np.array([0.0, 0.5, 12.3, 75.0, 145.0], dtype=np.float32)
    z = radar.to_model_space(vals)
    assert z.min() >= 0.0 and z.max() <= 1.0
    np.testing.assert_allclose(radar.from_model_space(z), vals, atol=1e-4)
    zt = radar.to_model_space(torch.from_numpy(vals))
    torch.testing.assert_close(radar.from_model_space(zt), torch.from_numpy(vals), atol=1e-4, rtol=1e-4)

    # Full-True mask matches unmasked aml.metrics identically
    rng = np.random.default_rng(42)
    truth = rng.gamma(0.4, 3.0, size=(6, 16, 16)).astype(np.float32)
    pred = np.clip(truth[:, None] + rng.normal(0.0, 1.0, size=(6, 4, 16, 16)), 0.0, None).astype(np.float32)
    all_true = np.ones_like(truth, dtype=bool)

    got = radar.masked_summary(pred, truth, all_true, chunk=2)
    ref = metrics.summary(pred, truth)
    for k in ref:
        if np.isnan(ref[k]):
            assert np.isnan(got[k])
        else:
            assert got[k] == pytest.approx(ref[k], rel=1e-5, abs=1e-5)

    rh_got = radar.masked_rank_hist(pred, truth, all_true, seed=42, chunk=2)
    assert rh_got.shape == (5,) and rh_got.sum() == pytest.approx(1.0)

    # Masked-out pixels with extreme garbage must be ignored completely by metrics and masked_mse
    mask = np.ones_like(truth, dtype=bool)
    mask[:, :4, :4] = False
    pred_dirty, truth_dirty = pred.copy(), truth.copy()
    pred_dirty[:, :, :4, :4] = 9999.0
    truth_dirty[:, :4, :4] = 0.0
    s_clean = radar.masked_summary(pred, truth, mask, chunk=3)
    s_dirty = radar.masked_summary(pred_dirty, truth_dirty, mask, chunk=3)
    for k in s_clean:
        if not np.isnan(s_clean[k]):
            assert s_dirty[k] == pytest.approx(s_clean[k], rel=1e-6, abs=1e-6)

    p_t = torch.tensor([[[[1.0, 100.0]]]], requires_grad=True)
    y_t = torch.tensor([[[[3.0, 0.0]]]])
    m_t = torch.tensor([[[[1.0, 0.0]]]])
    loss = radar_train.masked_mse(p_t, y_t, m_t)
    assert loss.item() == pytest.approx(4.0)
    loss.backward()
    assert p_t.grad[0, 0, 0, 1].item() == 0.0  # zero gradient on masked-out pixel


def test_phase2_splits_train_resume_eval_and_plots(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))

    # Build tiny synthetic monthly radar files (2021 train, 2022 val, 2023 test) at 32 x 32 for fast CPU test
    rng = np.random.default_rng(42)
    h = w = 32
    lat, lon = _synthetic_lcc_grid(h, w)
    dummy_spec = radar.CropSpec(
        native_shape=(h * 8, w * 8), grid4_shape=(h, w),
        y0=0, y1=h, x0=0, x1=w,
        transpose=False, flip_y=False, flip_x=False,
        lat=lat.astype(np.float32), lon=lon.astype(np.float32),
    )

    for ym, start_iso in (("202107", "2021-07-15T00:00"),
                          ("202207", "2022-07-15T00:00"),
                          ("202307", "2023-07-15T00:00")):
        n = 6
        X = rng.gamma(0.5, 2.0, size=(n, h, w)).astype(np.float32)
        Y = np.clip(X * 1.4 + rng.gamma(0.3, 1.5, size=(n, h, w)), 0.0, 120.0).astype(np.float32)
        M = np.ones((n, h, w), dtype=bool)
        M[:, :2, :2] = False
        Y[~M] = 0.0
        t = np.datetime64(start_iso, "ns") + np.arange(n) * np.timedelta64(1, "h")
        radar.save_month_npz(ym, X, Y, M, t, dummy_spec, np.full(n, 6, dtype=np.uint8))

    rep = radar.build_radar_splits()
    assert not paths.data_dir().exists()  # never touches T1's data/
    assert rep["train"]["n_hours"] == 6 and rep["val"]["n_hours"] == 6 and rep["test"]["n_hours"] == 6
    with pytest.raises(PermissionError):
        radar.load_radar_split("test")
    Xt, _, _, _ = radar.load_radar_split("test", allow_test=True)
    assert Xt.shape == (6, h, w)

    # 1. Bilinear ERA5 floor on 4 km radar
    rb = radar_train.evaluate_radar("radar_bilinear", "val")
    assert rb["model"] == "radar_bilinear" and rb["n_members"] == 1
    assert rb["all"]["crps"] == pytest.approx(rb["all"]["mae"], rel=1e-5)
    json.dumps(rb, allow_nan=False)

    # 2. Masked U-Net train -> resume -> predict -> eval
    cfg_u = radar_train.load_config(
        "configs/radar_unet.yaml",
        batch_size=2, num_workers=0, max_epochs=1, max_steps=1, amp=False, predict_batch=4,
    )
    su1 = radar_train.train(cfg_u)
    ck_u = paths.checkpoint_dir("radar_unet")
    assert (ck_u / "last.pt").exists() and (ck_u / "best.pt").exists() and su1["epoch"] == 1
    su2 = radar_train.train({**cfg_u, "max_epochs": 2, "max_steps": 2})
    assert su2["epoch"] == 2 and len(su2["history"]) == 2
    pu = radar_train.write_preds(cfg_u, "val")
    assert pu.shape == (6, 1, h, w) and float(pu.min()) >= 0.0
    ru = radar_train.evaluate_radar("radar_unet", "val")
    assert ru["model"] == "radar_unet" and ru["checkpoint"] == "checkpoints/radar_unet/best.pt"
    assert ru["all"]["crps"] == pytest.approx(ru["all"]["mae"], rel=1e-5)
    json.dumps(ru, allow_nan=False)

    # 3. Masked Diffusion train -> resume -> predict -> eval
    cfg_d = radar_train.load_config(
        "configs/radar_diffusion.yaml",
        batch_size=2, num_workers=0, max_epochs=1, max_steps=1, amp=False, predict_batch=6,
        timesteps=20, ddim_steps=2, n_members=3, eval_every=1, val_eval_hours=4,
    )
    sd1 = radar_train.train(cfg_d)
    ck_d = paths.checkpoint_dir("radar_diffusion")
    assert (ck_d / "last.pt").exists() and (ck_d / "best.pt").exists() and sd1["epoch"] == 1
    sd2 = radar_train.train({**cfg_d, "max_epochs": 2, "max_steps": 2})
    assert sd2["epoch"] == 2 and len(sd2["history"]) == 2
    pd_arr = radar_train.write_preds(cfg_d, "val")
    assert pd_arr.shape == (6, 3, h, w) and float(pd_arr.min()) >= 0.0
    assert float(pd_arr.std(axis=1).mean()) > 0.0  # stochastic ensemble diversity
    rd = radar_train.evaluate_radar("radar_diffusion", "val")
    assert rd["model"] == "radar_diffusion" and rd["n_members"] == 3
    assert len(rd["rank_hist"]) == 4 and sum(rd["rank_hist"]) == pytest.approx(1.0)
    json.dumps(rd, allow_nan=False)

    # 4. Verify contract predict() works at full 128 x 128 radar resolution on both models
    m_u, _ = radar_train.load_best("radar_unet")
    m_d, _ = radar_train.load_best("radar_diffusion")
    x128 = np.zeros((1, 128, 128), dtype=np.float32)
    assert radar_train.predict(m_u, x128, n_members=1).shape == (1, 1, 128, 128)
    assert radar_train.predict(m_d, x128, n_members=2, ddim_steps=2, timesteps=20, seed=42).shape == (1, 2, 128, 128)

    # 5. Comparison figures (panels + spectra)
    f_panels = radar_train.plot_radar_panels("val")
    f_spec = radar_train.plot_radar_spectra("val")
    assert f_panels.exists() and f_panels.stat().st_size > 5_000
    assert f_spec.exists() and f_spec.stat().st_size > 5_000
# done
