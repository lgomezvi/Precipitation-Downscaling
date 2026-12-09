"""Integration test on the 48 h fixtures: build_dataset -> unet train/resume -> preds ->
eval (unet + bilinear) -> T1 figure. Everything goes to a temp AML_ROOT; no Drive, CPU only.

Fixture hours are copied into fake 2021 / 2022 months so every split has data.
"""
import importlib.util
import json

import numpy as np
import pytest
import torch

from aml import data, paths

spec = importlib.util.spec_from_file_location("build_dataset", paths.REPO / "scripts" / "build_dataset.py")
build_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_dataset)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    X, Y, t, lat, _ = data.load_fixtures()
    raw = paths.raw_monthly_dir()
    raw.mkdir(parents=True)
    shift = lambda years: (t.astype("datetime64[D]") - np.timedelta64(365 * years, "D")
                           + (t - t.astype("datetime64[D]")))
    np.savez(raw / "2021_07.npz", X=X, Y=Y, time=shift(2))
    # val month uses the other key names and a north-to-south latitude, to test detection + flip
    np.savez(raw / "2022_07.npz", era5=X[:, ::-1], pardig=Y[:, ::-1], time=shift(1), latitude=lat[::-1])
    np.savez(raw / "2023_07.npz", X=X, Y=Y, time=t, latitude=lat)
    return tmp_path


def test_build_dataset(root):
    report = build_dataset.build(paths.raw_monthly_dir(), paths.data_dir())
    X, Y, _, _, _ = data.load_fixtures()
    for split in data.SPLITS:
        assert report[split]["n_hours"] == 48
        np.testing.assert_array_equal(np.load(paths.split_file("Y", split)), Y)  # flip undone
    assert report["alignment"]["ok"]
    assert len(np.load(paths.eval_idx_path("test"))) == 48
    assert np.load(paths.split_file("t", "val"))[0] == np.datetime64("2022-07-14T00")
    with pytest.raises(FileExistsError):
        build_dataset.build(paths.raw_monthly_dir(), paths.data_dir())


def test_unet_eval_plots(root):
    from aml import eval as aml_eval, plots, unet

    build_dataset.build(paths.raw_monthly_dir(), paths.data_dir())
    cfg = unet.load_config("configs/unet.yaml", batch_size=8, num_workers=0, max_epochs=1,
                           amp=False, predict_batch=16)
    s1 = unet.train(cfg)
    ck = paths.checkpoint_dir("unet")
    assert (ck / "last.pt").exists() and (ck / "best.pt").exists() and s1["epoch"] == 1

    s2 = unet.train({**cfg, "max_epochs": 2})  # resumes from last.pt
    assert s2["epoch"] == 2 and len(s2["history"]) == 2

    pred = unet.write_preds("val", batch_size=16)
    assert pred.shape == (48, 1, 64, 64) and pred.min() >= 0
    p5 = unet.predict(unet.load_best(), np.zeros((2, 64, 64), np.float32), n_members=5)
    assert p5.shape == (2, 5, 64, 64) and p5.dtype == np.float32

    for model in ("unet", "bilinear"):
        res = aml_eval.evaluate(model, "val")
        on_disk = json.loads(paths.metrics_path(model, "val").read_text())
        assert on_disk["n_hours"] == 48 and on_disk["n_members"] == 1
        assert set(on_disk["all"]) == {"rmse", "mae", "bias", "crps", "csi_1", "csi_5", "csi_10"}
        assert on_disk["all"]["crps"] == pytest.approx(on_disk["all"]["mae"], rel=1e-5)
        assert len(on_disk["spectrum"]["wavenumber"]) == 32 and on_disk["rank_hist"] == []
        assert res["checkpoint"] == (None if model == "bilinear" else "checkpoints/unet/best.pt")

    with pytest.raises(PermissionError):
        aml_eval.evaluate("unet", "test")  # test locked without --allow-test

    plots.t1_figure()
    assert (paths.figures_dir() / "t1_val_panels.png").stat().st_size > 10_000
    plots.plot_spectra([on_disk])


def test_compute_metrics_ensemble(fake_mmh, rng):
    from aml import eval as aml_eval
    pred = fake_mmh[:, None] * rng.uniform(0.5, 1.5, (4, 10, 1, 1)).astype(np.float32)
    res = aml_eval.compute_metrics(pred, fake_mmh, "fake", "val")
    assert len(res["rank_hist"]) == 11 and res["n_members"] == 10
    json.dumps(res, allow_nan=False)  # valid JSON
# done
