"""CPU unit and integration tests for T5 terrain ablation. No GPU, no Drive, no network."""
import importlib.util
import json

import numpy as np
import pytest
import torch

from aml import data, eval as aml_eval, paths, terrain, unet

_spec_bd = importlib.util.spec_from_file_location("build_dataset", paths.REPO / "scripts" / "build_dataset.py")
build_dataset = importlib.util.module_from_spec(_spec_bd)
_spec_bd.loader.exec_module(build_dataset)

_spec_et = importlib.util.spec_from_file_location("extract_terrain", paths.REPO / "scripts" / "extract_terrain.py")
extract_terrain = importlib.util.module_from_spec(_spec_et)
_spec_et.loader.exec_module(extract_terrain)


def test_interpolate_to_grid_handles_descending_lat():
    lat_asc = np.arange(32.0, 40.5, 0.25)
    lon_asc = np.arange(123.5, 132.0, 0.25)
    glat, glon = np.meshgrid(lat_asc, lon_asc, indexing="ij")
    field = 2.0 * glat + 3.0 * glon  # linear -> bilinear interpolation is exact

    out_asc = terrain.interpolate_to_grid(field, lat_asc, lon_asc)
    out_desc = terrain.interpolate_to_grid(field[::-1, :], lat_asc[::-1], lon_asc)

    tlat, tlon = np.meshgrid(data.GRID_LAT, data.GRID_LON, indexing="ij")
    expected = (2.0 * tlat + 3.0 * tlon).astype(np.float32)

    assert out_asc.shape == (64, 64) and out_asc.dtype == np.float32
    np.testing.assert_allclose(out_asc, expected, atol=1e-4)
    np.testing.assert_allclose(out_desc, expected, atol=1e-4)


def test_normalize_terrain_gravity_and_clipping():
    lat = np.arange(40.25, 31.75, -0.25)  # ERA5 north-to-south order
    lon = np.arange(123.5, 132.0, 0.25)
    glat, glon = np.meshgrid(lat, lon, indexing="ij")

    # Negative ocean artifacts + peak ~1000 m in east
    raw_elev_m = np.where(glon >= 127.0, 1000.0 * (glon - 127.0) / 5.0, -5.0)
    geopotential = raw_elev_m * terrain.GRAVITY
    lsm = np.where(glat >= 36.0, 1.02, -0.01)  # slight out-of-range values to check clamping

    elev, lsm_out = terrain.normalize_terrain(geopotential, lsm, lat, lon)
    assert elev.shape == (64, 64) and elev.dtype == np.float32
    assert lsm_out.shape == (64, 64) and lsm_out.dtype == np.float32
    assert float(elev.min()) == 0.0
    assert float(elev.max()) == pytest.approx(1.0, abs=1e-5)
    assert float(lsm_out.min()) >= 0.0 and float(lsm_out.max()) <= 1.0
    assert elev[:, -1].mean() > elev[:, 0].mean()  # east higher than west
    assert lsm_out[-1, :].mean() > lsm_out[0, :].mean()  # north more land than south


def test_load_static_and_dataset_shapes(tmp_path, monkeypatch, fake_mmh):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        terrain.load_static()

    sdir = paths.static_dir()
    sdir.mkdir(parents=True)
    elev = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    lsm = (elev > 0.5).astype(np.float32)
    np.save(sdir / "elev.npy", elev)
    np.save(sdir / "lsm.npy", lsm)

    static = terrain.load_static()
    assert static.shape == (2, 64, 64) and static.dtype == np.float32

    base_ds = data.DownscalingDataset(fake_mmh, fake_mmh)
    terr_ds = terrain.TerrainDataset(fake_mmh, fake_mmh, static)
    x0_base, y0_base = base_ds[0]
    x0_terr, y0_terr = terr_ds[0]

    assert x0_terr.shape == (3, 64, 64) and y0_terr.shape == (1, 64, 64)
    torch.testing.assert_close(x0_terr[0:1], x0_base)
    torch.testing.assert_close(x0_terr[1:], torch.from_numpy(static))
    torch.testing.assert_close(y0_terr, y0_base)

    fig_path = extract_terrain.save_check_figure(elev, lsm)
    assert fig_path.exists() and fig_path.stat().st_size > 5_000


def test_unet_terrain_pipeline_and_default_unet_intact(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    X, Y, t, lat, _ = data.load_fixtures()
    raw = paths.raw_monthly_dir()
    raw.mkdir(parents=True)
    shift = lambda years: (t.astype("datetime64[D]") - np.timedelta64(365 * years, "D")
                           + (t - t.astype("datetime64[D]")))
    np.savez(raw / "2021_07.npz", X=X, Y=Y, time=shift(2), latitude=lat)
    np.savez(raw / "2022_07.npz", X=X, Y=Y, time=shift(1), latitude=lat)
    np.savez(raw / "2023_07.npz", X=X, Y=Y, time=t, latitude=lat)
    build_dataset.build(paths.raw_monthly_dir(), paths.data_dir())

    # Write synthetic static terrain channels
    sdir = paths.static_dir()
    sdir.mkdir(parents=True)
    np.save(sdir / "elev.npy", np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64))
    np.save(sdir / "lsm.npy", np.ones((64, 64), dtype=np.float32))

    # Default T1 U-Net config and architecture remain intact
    default_cfg = unet.load_config("configs/unet.yaml")
    assert default_cfg["model"] == "unet" and default_cfg["use_terrain"] is False
    assert unet.build_model().inp.in_channels == 1

    # Train unet_terrain for 1 step (epoch 1) and resume to step 2 (epoch 2)
    cfg = unet.load_config("configs/unet_terrain.yaml", batch_size=4, num_workers=0,
                           max_epochs=1, max_steps=1, amp=False, predict_batch=16)
    assert cfg["model"] == "unet_terrain" and cfg["use_terrain"] is True

    s1 = unet.train(cfg)
    ck = paths.checkpoint_dir("unet_terrain")
    assert (ck / "last.pt").exists() and (ck / "best.pt").exists() and s1["epoch"] == 1
    assert not paths.checkpoint_dir("unet").exists()  # never writes to T1's checkpoint dir

    s2 = unet.train({**cfg, "max_epochs": 2, "max_steps": 2})
    assert s2["epoch"] == 2 and len(s2["history"]) == 2

    # Write val predictions and verify contract predict() signature works automatically
    pred = unet.write_preds("val", batch_size=16, model_name="unet_terrain")
    assert pred.shape == (48, 1, 64, 64) and pred.min() >= 0
    model = unet.load_best(model_name="unet_terrain")
    assert model.inp.in_channels == 3
    p3 = unet.predict(model, np.zeros((2, 64, 64), np.float32), 3)
    assert p3.shape == (2, 3, 64, 64) and p3.dtype == np.float32 and p3.min() >= 0

    # Score through eval.py without modifying eval.py
    res = aml_eval.evaluate("unet_terrain", "val")
    on_disk = json.loads(paths.metrics_path("unet_terrain", "val").read_text())
    assert on_disk["model"] == "unet_terrain"
    assert on_disk["checkpoint"] == "checkpoints/unet_terrain/best.pt"
    assert on_disk["n_hours"] == 48 and on_disk["n_members"] == 1
    assert on_disk["all"]["crps"] == pytest.approx(on_disk["all"]["mae"], rel=1e-5)
    assert res["model"] == "unet_terrain"
    json.dumps(on_disk, allow_nan=False)
# done
