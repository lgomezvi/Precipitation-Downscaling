"""Fast CPU unit tests for T6 Chungcheong flood case study (no Drive, no GPU)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aml import data, flood, paths, radar


def _make_synthetic_radar_grid(h: int = 24, w: int = 24):
    """Curvilinear synthetic 4 km-like (lat, lon) grid centered on Chungcheong inside Korea box."""
    yy, xx = np.meshgrid(np.linspace(-1.2, 1.2, h), np.linspace(-1.4, 1.4, w), indexing="ij")
    # Mild Lambert-like curvature to ensure non-rectilinear interpolation is tested
    lat = (36.5 + yy - 0.04 * (xx ** 2)).astype(np.float32)
    lon = (127.5 + xx + 0.03 * yy * xx).astype(np.float32)
    return lat, lon


def _build_synthetic_workspace(tmp_path: Path, include_optional: bool = True) -> dict:
    """Create a complete synthetic AML_ROOT with 10 km & 4 km 2023 test splits and preds."""
    rng = np.random.default_rng(123)
    h4, w4 = 24, 24
    lat4, lon4 = _make_synthetic_radar_grid(h4, w4)

    # 10 km full test timeline: 4 non-flood wet hours + 12 flood hours (incl 2023-07-15T00) + 2 extra
    t_nonflood_early = np.array(["2023-06-10T00", "2023-06-10T01", "2023-06-10T02", "2023-06-10T03"], dtype="datetime64[ns]")
    t_flood_10 = np.arange(
        np.datetime64("2023-07-14T18", "h"),
        np.datetime64("2023-07-15T06", "h"),
        np.timedelta64(1, "h"),
    ).astype("datetime64[ns]")  # 12 hours including 2023-07-15T00
    t_nonflood_late = np.array(["2023-08-20T12", "2023-08-20T13"], dtype="datetime64[ns]")
    t_10_full = np.concatenate([t_nonflood_early, t_flood_10, t_nonflood_late])
    n10 = len(t_10_full)

    # Eval subset on 10 km includes 2 non-flood hours + all 12 flood hours
    eidx_10 = np.array([1, 2, *range(4, 16)], dtype=np.int64)

    # Build spatially structured 10 km fields (Gaussian storm centered over Chungcheong)
    glat, glon = np.meshgrid(data.GRID_LAT, data.GRID_LON, indexing="ij")
    storm_10 = np.exp(-(((glat - 36.5) / 0.8) ** 2 + ((glon - 127.5) / 0.9) ** 2)).astype(np.float32)
    amp_10 = np.linspace(5.0, 25.0, n10, dtype=np.float32)
    amp_10[10] = 65.0  # strong peak at 2023-07-15T00 (index 4 + 6 = 10)
    X_10 = np.clip(amp_10[:, None, None] * 0.45 * storm_10[None] + rng.uniform(0, 0.5, (n10, 64, 64)), 0, 75).astype(np.float32)
    Y_10 = np.clip(amp_10[:, None, None] * 1.15 * storm_10[None], 0, 75.0).astype(np.float32)

    d_dir = tmp_path / "data"
    d_dir.mkdir(parents=True, exist_ok=True)
    np.save(d_dir / "X_test.npy", X_10)
    np.save(d_dir / "Y_test.npy", Y_10)
    np.save(d_dir / "t_test.npy", t_10_full)
    np.save(d_dir / "eval_idx_test.npy", eidx_10)

    # Radar full test timeline: drop 2 hours from t_flood_10 to test strict intersection (10 aligned hours)
    # Kept: 2023-07-14T20 .. 2023-07-15T05 (still includes 2023-07-15T00!)
    t_radar_flood = t_flood_10[2:]  # 10 hours
    t_radar_extra = np.array(["2023-07-01T00", "2023-07-25T12"], dtype="datetime64[ns]")
    t_radar_full = np.concatenate([t_radar_extra[:1], t_radar_flood, t_radar_extra[1:]])
    nr = len(t_radar_full)
    eidx_r = np.arange(nr, dtype=np.int64)

    storm_4 = np.exp(-(((lat4 - 36.5) / 0.55) ** 2 + ((lon4 - 127.5) / 0.65) ** 2)).astype(np.float32)
    amp_r = np.linspace(10.0, 45.0, nr, dtype=np.float32)
    amp_r[5] = 95.0  # 2023-07-15T00 exceeds PARDIG 75 mm/h cap!
    X_r = np.clip(amp_r[:, None, None] * 0.35 * storm_4[None], 0, 75).astype(np.float32)
    Y_r = np.clip(amp_r[:, None, None] * storm_4[None], 0, 150).astype(np.float32)
    M_r = np.ones((nr, h4, w4), dtype=bool)
    # Mask out corners outside radar range
    M_r[:, :2, :2] = False
    M_r[:, -2:, -2:] = False
    Y_r[~M_r] = 0.0

    r_splits = tmp_path / "radar" / "splits"
    r_splits.mkdir(parents=True, exist_ok=True)
    np.save(r_splits / "X_test.npy", X_r)
    np.save(r_splits / "Y_test.npy", Y_r)
    np.save(r_splits / "M_test.npy", M_r)
    np.save(r_splits / "t_test.npy", t_radar_full)
    np.save(r_splits / "eval_idx_test.npy", eidx_r)

    spec = radar.CropSpec(
        native_shape=(h4 * 8, w4 * 8),
        grid4_shape=(h4, w4),
        y0=0, y1=h4, x0=0, x1=w4,
        transpose=False, flip_y=False, flip_x=False,
        lat=lat4, lon=lon4,
    )
    radar.save_crop_spec(spec, tmp_path / "radar" / "grid_4km_128x128.npz")

    # Predictions on 10 km eval subset
    p_dir = tmp_path / "preds"
    p_dir.mkdir(parents=True, exist_ok=True)
    y_e = Y_10[eidx_10]
    x_e = X_10[eidx_10]

    np.save(p_dir / "bilinear_test.npy", x_e[:, None].astype(np.float16))
    # Blurred U-Net underpredicts peaks
    unet_p = np.clip(0.55 * y_e, 0, 75)[:, None].astype(np.float16)
    np.save(p_dir / "unet_test.npy", unet_p)

    # Generative ensembles (M=4 in unit tests for speed)
    m_ens = 4
    gan_p = np.clip(
        y_e[:, None] * (0.85 + 0.15 * rng.normal(size=(len(eidx_10), m_ens, 64, 64))), 0, 75
    ).astype(np.float16)
    diff_p = np.clip(
        y_e[:, None] * (0.95 + 0.12 * rng.normal(size=(len(eidx_10), m_ens, 64, 64))), 0, 75
    ).astype(np.float16)
    np.save(p_dir / "gan_test.npy", gan_p)
    np.save(p_dir / "diffusion_test.npy", diff_p)

    if include_optional:
        np.save(p_dir / "unet_terrain_test.npy", np.clip(0.52 * y_e, 0, 75)[:, None].astype(np.float16))
        diff_res_p = np.clip(
            y_e[:, None] * (0.98 + 0.10 * rng.normal(size=(len(eidx_10), m_ens, 64, 64))), 0, 75
        ).astype(np.float16)
        np.save(p_dir / "diffusion_residual_test.npy", diff_res_p)
        np.save(p_dir / "mixed_test.npy", np.concatenate([diff_p, gan_p], axis=1).astype(np.float16))

        # Native 4 km radar model predictions
        np.save(p_dir / "radar_bilinear_test.npy", X_r[eidx_r, None].astype(np.float16))
        np.save(p_dir / "radar_unet_test.npy", np.clip(0.65 * Y_r[eidx_r], 0, 150)[:, None].astype(np.float16))
        r_diff = np.clip(
            Y_r[eidx_r, None] * (0.97 + 0.08 * rng.normal(size=(len(eidx_r), m_ens, h4, w4))), 0, 150
        ).astype(np.float16)
        np.save(p_dir / "radar_diffusion_test.npy", r_diff)

    return {"n_aligned": len(t_radar_flood), "lat4": lat4, "lon4": lon4}


def test_align_flood_timestamps_strict_intersection():
    t10 = np.array([
        "2023-07-12T23:00",  # before window
        "2023-07-13T00:00",
        "2023-07-14T12:00",
        "2023-07-15T00:00",
        "2023-07-16T23:00",
        "2023-07-17T00:00",  # after window
    ], dtype="datetime64[ns]")
    eidx10 = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    # Radar misses 2023-07-14T12 and uses datetime64[h]
    tr = np.array([
        "2023-07-12T23",
        "2023-07-13T00",
        "2023-07-15T00",
        "2023-07-16T23",
        "2023-07-17T00",
    ], dtype="datetime64[h]")
    eidxr = np.array([1, 2, 3], dtype=np.int64)

    aligned = flood.align_flood_timestamps(t10, eidx10, tr, eidxr)
    expected = np.array(["2023-07-13T00:00", "2023-07-15T00:00", "2023-07-16T23:00"], dtype="datetime64[m]")
    assert np.array_equal(aligned.timestamps, expected)
    assert np.array_equal(t10[aligned.idx_10km_full].astype("datetime64[m]"), expected)
    assert np.array_equal(tr[aligned.idx_radar_full].astype("datetime64[m]"), expected)
    assert np.array_equal(tr[eidxr[aligned.idx_radar_eval]].astype("datetime64[m]"), expected)


def test_align_flood_timestamps_raises_on_disjoint():
    t10 = np.array(["2023-07-13T00", "2023-07-13T01"], dtype="datetime64[h]")
    tr = np.array(["2023-07-15T00", "2023-07-15T01"], dtype="datetime64[h]")
    with pytest.raises(ValueError, match="No intersecting UTC timestamps"):
        flood.align_flood_timestamps(t10, np.array([0, 1]), tr)


def test_interpolate_10km_to_radar_exact_linear_and_clamp():
    lat4, lon4 = _make_synthetic_radar_grid(16, 16)
    glat, glon = np.meshgrid(data.GRID_LAT, data.GRID_LON, indexing="ij")

    # Exact linear function of (lat, lon) must be reproduced to float32 precision
    field_lin = (2.5 * (glat - 33.0) + 1.2 * (glon - 124.5) + 0.5).astype(np.float32)
    expected = (2.5 * (lat4 - 33.0) + 1.2 * (lon4 - 124.5) + 0.5).astype(np.float32)

    out3 = flood.interpolate_10km_to_radar(field_lin[None], lat4, lon4)
    assert out3.shape == (1, 16, 16)
    assert np.allclose(out3[0], expected, atol=1e-4)

    # 4D ensemble input with negative values gets clamped to >= 0
    neg_field = np.stack([field_lin, -5.0 * np.ones_like(field_lin)], axis=0)[None]  # (1, 2, 64, 64)
    out4 = flood.interpolate_10km_to_radar(neg_field, lat4, lon4)
    assert out4.shape == (1, 2, 16, 16)
    assert np.allclose(out4[0, 0], expected, atol=1e-4)
    assert np.all(out4[0, 1] == 0.0)

    # Out-of-domain radar pixel is cleanly flagged by domain_mask_10km and zeroed (no NaN)
    lat_oob = lat4.copy()
    lat_oob[0, 0] = 45.0
    dom = flood.domain_mask_10km(lat_oob, lon4)
    assert not dom[0, 0]
    assert dom[1:, 1:].all()
    out_oob = flood.interpolate_10km_to_radar(field_lin[None], lat_oob, lon4)
    assert np.isfinite(out_oob).all()
    assert out_oob[0, 0, 0] == 0.0


def test_select_peak_hours_anchors_key_hour_and_spaces_peaks():
    ts = np.arange(
        np.datetime64("2023-07-13T00", "h"),
        np.datetime64("2023-07-17T00", "h"),
        np.timedelta64(1, "h"),
    ).astype("datetime64[m]")
    assert len(ts) == 96
    scores = np.zeros(96, dtype=np.float32)
    # Create a cluster of huge scores around index 10-13, and smaller peaks elsewhere
    scores[10:14] = [20.0, 21.0, 22.0, 19.0]
    scores[30] = 15.0
    scores[48] = 1.0  # 2023-07-15T00:00 (not the top score, must still be anchored!)
    scores[65] = 18.0
    scores[82] = 14.0

    picked = flood.select_peak_hours(ts, scores, n_hours=5, min_gap_hours=4)
    assert len(picked) == 5
    assert np.all(np.diff(picked) > 0)  # chronological
    assert 48 in picked  # 2023-07-15T00 always included
    assert 12 in picked  # top of the first cluster
    assert 11 not in picked  # spaced apart from 12


def test_score_against_radar_matches_masked_summary_and_ignores_masked_pixels():
    rng = np.random.default_rng(7)
    truth = rng.gamma(1.0, 4.0, size=(6, 16, 16)).astype(np.float32)
    truth[0, 5, 5] = 92.0  # > 75 mm/h radar extreme
    mask = np.ones((6, 16, 16), dtype=bool)
    mask[:, :3, :3] = False
    truth[~mask] = 0.0

    pred = np.clip(truth[:, None] * 0.8 + rng.normal(0, 1.0, (6, 4, 16, 16)), 0, 75).astype(np.float32)
    # Inject absurd values inside masked-out corners: must have zero impact on metrics/peaks
    pred_dirty = pred.copy()
    pred_dirty[:, :, :3, :3] = 9999.0

    s_clean = flood.score_against_radar(pred, truth, mask, label="Test", grid_group="10km_to_4km")
    s_dirty = flood.score_against_radar(pred_dirty, truth, mask, label="Test", grid_group="10km_to_4km")
    ref = radar.masked_summary(pred, truth, mask)

    for k in ("rmse", "mae", "bias", "crps", "csi_1", "csi_5", "csi_10"):
        assert np.isclose(s_clean["all"][k], ref[k], equal_nan=True)
        assert np.isclose(s_dirty["all"][k], ref[k], equal_nan=True)
    assert np.isclose(s_clean["extremes"]["peak_mmh"], s_dirty["extremes"]["peak_mmh"])
    assert s_clean["extremes"]["mean_spread_mmh"] > 0.0

    tstats = flood.radar_truth_stats(truth, mask)
    assert tstats["peak_mmh"] == pytest.approx(92.0)
    assert tstats["n_pixels_gt_75"] >= 1


def test_run_flood_study_requires_allow_test(tmp_path, monkeypatch):
    _build_synthetic_workspace(tmp_path, include_optional=False)
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    with pytest.raises(PermissionError):
        flood.run_flood_study(allow_test=False)


def test_run_flood_study_end_to_end_full(tmp_path, monkeypatch, capsys):
    info = _build_synthetic_workspace(tmp_path, include_optional=True)
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    data_files_before = sorted(p.name for p in (tmp_path / "data").iterdir())

    report = flood.run_flood_study(allow_test=True, n_panel_hours=4)
    stdout = capsys.readouterr().out

    # Data directory must never be modified
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == data_files_before

    # Metrics JSON exists and parses cleanly
    json_path = flood.metrics_out_path()
    assert json_path.exists()
    loaded = json.loads(json_path.read_text())
    assert loaded["event"]["n_hours"] == info["n_aligned"]
    assert "2023-07-15T00:00" in loaded["event"]["selected_panel_hours_utc"]
    assert loaded["event"]["primary_diffusion_model"] == "diffusion_residual"
    assert loaded["radar_truth"]["peak_mmh"] > 75.0
    assert loaded["models_10km"]["pardig"]["extremes"]["peak_mmh"] <= 75.0 + 1e-4

    for m10 in ("era5", "pardig", "unet", "unet_terrain", "gan", "diffusion", "diffusion_residual", "mixed"):
        assert m10 in loaded["models_10km"]
        assert loaded["models_10km"][m10]["all"]["crps"] is not None

    for m4 in ("radar_bilinear", "radar_unet", "radar_diffusion"):
        assert m4 in loaded["models_4km"]

    # All 4 main figures + companion 10 km vs 4 km figure generated and non-empty
    for fig_p in (
        flood.panels_figure_path(),
        flood.timeseries_figure_path(),
        flood.summary_figure_path(),
        flood.comparison_figure_path(),
    ):
        assert fig_p.exists() and fig_p.stat().st_size > 1000

    # Printed markdown table has both 10 km and separated native 4 km sections
    assert "| Model | M | RMSE |" in stdout
    assert "Native 4 km Radar-Trained Models" in stdout
    assert report["figures"]["comparison_10km_vs_4km"] == str(flood.comparison_figure_path())


def test_run_flood_study_without_optional_models_falls_back_cleanly(tmp_path, monkeypatch):
    _build_synthetic_workspace(tmp_path, include_optional=False)
    monkeypatch.setenv("AML_ROOT", str(tmp_path))

    report = flood.run_flood_study(allow_test=True, n_panel_hours=4)
    assert report["event"]["primary_diffusion_model"] == "diffusion"
    assert "radar_diffusion" not in report["models_4km"]
    assert "comparison_10km_vs_4km" not in report["figures"]
    assert not flood.comparison_figure_path().exists()
    assert flood.panels_figure_path().exists()
    assert flood.timeseries_figure_path().exists()
    assert flood.summary_figure_path().exists()


def test_no_hardcoded_drive_paths_in_flood_module():
    src = (paths.REPO / "src" / "aml" / "flood.py").read_text(encoding="utf-8")
    assert "/content/drive" not in src
    assert "MyDrive" not in src
# done
