"""CPU unit tests and fixture integration test for aml.diffusion (T2)."""
import importlib.util
import json

import numpy as np
import pytest
import torch

from aml import data, diffusion, eval as aml_eval, paths, plots

spec = importlib.util.spec_from_file_location("build_dataset", paths.REPO / "scripts" / "build_dataset.py")
build_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_dataset)


def test_cosine_schedule_properties():
    sa, s1 = diffusion.cosine_schedule(1000)
    assert sa.shape == (1000,) and s1.shape == (1000,)
    assert torch.allclose(sa**2 + s1**2, torch.ones(1000), atol=1e-5)
    assert torch.all(sa[:-1] >= sa[1:]) and sa[0] > sa[-1]  # non-increasing signal


def test_predict_shape_range_and_diversity(fake_mmh):
    m = diffusion.build_model()
    out = diffusion.predict(m, fake_mmh[:2], n_members=3, ddim_steps=3, batch_size=4, seed=42)
    assert out.shape == (2, 3, 64, 64) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= data.MAX_MMH + 1e-4
    assert not np.allclose(out[:, 0], out[:, 1])  # independent noise -> diverse members


def test_diffusion_train_resume_eval_plots(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    X, Y, t, lat, _ = data.load_fixtures()
    raw = paths.raw_monthly_dir()
    raw.mkdir(parents=True)
    shift = lambda years: (t.astype("datetime64[D]") - np.timedelta64(365 * years, "D")
                           + (t - t.astype("datetime64[D]")))
    np.savez(raw / "2021_07.npz", X=X, Y=Y, time=shift(2))
    np.savez(raw / "2022_07.npz", X=X, Y=Y, time=shift(1), latitude=lat)
    np.savez(raw / "2023_07.npz", X=X, Y=Y, time=t, latitude=lat)
    build_dataset.build(raw, paths.data_dir())

    cfg = diffusion.load_config(
        "configs/diffusion.yaml",
        batch_size=4, num_workers=0, max_epochs=1, max_steps=1,
        amp=False, ddim_steps=3, n_members=2, eval_every=1, predict_batch=16,
    )
    s1 = diffusion.train(cfg)
    ck = paths.checkpoint_dir("diffusion")
    assert (ck / "last.pt").exists() and (ck / "best.pt").exists()
    assert s1["epoch"] == 1 and s1["step"] == 1

    # Resume from last.pt for epoch 2
    s2 = diffusion.train({**cfg, "max_epochs": 2, "max_steps": 2})
    assert s2["epoch"] == 2 and s2["step"] == 2 and len(s2["history"]) == 2

    pred = diffusion.write_preds("val", n_members=4, ddim_steps=3, batch_size=32)
    assert pred.shape == (48, 4, 64, 64)

    res = aml_eval.evaluate("diffusion", "val")
    on_disk = json.loads(paths.metrics_path("diffusion", "val").read_text())
    assert on_disk["n_members"] == 4 and len(on_disk["rank_hist"]) == 5
    assert res["checkpoint"] == "checkpoints/diffusion/best.pt"

    plots.t2_figure()
    assert (paths.figures_dir() / "t2_val_members.png").stat().st_size > 10_000
    assert (paths.figures_dir() / "t2_val_spectra.png").stat().st_size > 5_000
# done
