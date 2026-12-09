"""CPU tests for residual (CorrDiff) diffusion, mixed ensemble eval, and rank_hist plots."""
import json

import numpy as np
import torch

from aml import data, diffusion, eval as aml_eval, paths, plots, unet


def test_residual_predict_shape_and_diversity(fake_mmh):
    base_unet = unet.build_model()
    res_model = diffusion.build_model(residual=True)
    out = diffusion.predict(
        res_model, fake_mmh[:2], n_members=3, ddim_steps=2,
        batch_size=4, seed=42, base_unet=base_unet,
    )
    assert out.shape == (2, 3, 64, 64) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= data.MAX_MMH + 1e-4
    assert not np.allclose(out[:, 0], out[:, 1])


def test_residual_train_mixed_eval_and_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    X, Y, t, _, _ = data.load_fixtures()
    # Small 8-hour splits in temp AML_ROOT so CPU test stays fast (< 5 s)
    ddir = paths.data_dir()
    ddir.mkdir(parents=True)
    for split in ("train", "val"):
        np.save(paths.split_file("X", split), X[:8])
        np.save(paths.split_file("Y", split), Y[:8])
        np.save(paths.split_file("t", split), t[:8])
    np.save(paths.idx_train_path(), np.arange(8, dtype=np.int64))
    np.save(paths.eval_idx_path("val"), np.arange(8, dtype=np.int64))

    # Save a frozen U-Net checkpoint
    u_dir = paths.checkpoint_dir("unet")
    u_dir.mkdir(parents=True)
    torch.save({"model": unet.build_model().state_dict()}, u_dir / "best.pt")

    cfg = diffusion.load_config(
        "configs/diffusion_residual.yaml",
        batch_size=4, num_workers=0, max_epochs=1, max_steps=1,
        amp=False, ddim_steps=2, n_members=2, eval_every=1, predict_batch=16,
    )
    s1 = diffusion.train(cfg)
    r_dir = paths.checkpoint_dir("diffusion_residual")
    assert (r_dir / "last.pt").exists() and (r_dir / "best.pt").exists()
    assert s1["epoch"] == 1

    pred_r = diffusion.write_preds(
        "val", n_members=2, ddim_steps=2, batch_size=16,
        model_name="diffusion_residual", residual=True,
    )
    assert pred_r.shape == (8, 2, 64, 64)
    res_r = aml_eval.evaluate("diffusion_residual", "val")
    assert res_r["checkpoint"] == "checkpoints/diffusion_residual/best.pt"

    # Mixed 20-member (here 2 + 2 = 4) ensemble eval + calibration plots
    pdir = paths.preds_path("diffusion", "val").parent
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(paths.preds_path("diffusion", "val"), pred_r.astype(np.float16))
    np.save(paths.preds_path("gan", "val"), (pred_r * 0.9).astype(np.float16))
    aml_eval.evaluate("diffusion", "val")
    aml_eval.evaluate("gan", "val")
    res_m = aml_eval.evaluate("mixed", "val")
    assert res_m["n_members"] == 4 and len(res_m["rank_hist"]) == 5
    assert res_m["checkpoint"] == "mixed(diffusion+gan)"

    plots.calibration_figures("val")
    assert (paths.figures_dir() / "val_rank_hist.png").stat().st_size > 5_000
    assert (paths.figures_dir() / "val_spectra_all.png").stat().st_size > 5_000
    json.loads(paths.metrics_path("mixed", "val").read_text())
# done
