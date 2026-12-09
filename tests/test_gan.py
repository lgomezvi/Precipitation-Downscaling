"""CPU tests for the conditional GAN path."""
import numpy as np
import pytest
import torch

from aml import gan, paths
from aml.backbone import NoiseInjection
from aml.gan import _generator_objective, build_critic, build_generator, predict


def test_generator_objective_uses_mean_of_four_samples():
    target = torch.zeros(1, 1, 2, 2)
    offsets = torch.tensor([1.0, -1.0, 1.0, -1.0]).reshape(1, 4, 1, 1, 1)
    members = offsets.expand(1, 4, 1, 2, 2)
    scores = torch.zeros(1, 1, 1, 1)

    loss = _generator_objective(scores, members, target, mean_l1_weight=10.0)

    assert loss.item() == pytest.approx(0.0)


def test_patch_critic_returns_spatial_scores():
    critic = build_critic(base_channels=8)
    condition = torch.randn(2, 1, 64, 64)
    target = torch.randn(2, 1, 64, 64)

    scores = critic(torch.cat((condition, target), dim=1))

    assert scores.shape[0] == 2
    assert scores.ndim == 4
    assert scores.shape[-2] < 64 and scores.shape[-1] < 64


def test_predict_returns_reproducible_stochastic_members():
    torch.manual_seed(0)
    model = build_generator(channels=(8, 16, 32, 64)).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, NoiseInjection):
                module.weight.fill_(0.5)
    x = np.zeros((2, 64, 64), dtype=np.float32)

    first = predict(model, x, n_members=3, batch_size=1)
    second = predict(model, x, n_members=3, batch_size=1)

    assert first.shape == (2, 3, 64, 64)
    assert first.dtype == np.float32
    assert np.all(first >= 0)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first[:, 0], first[:, 1])


def test_predict_rejects_invalid_member_count():
    model = build_generator(channels=(8, 16, 32, 64))

    with pytest.raises(ValueError, match="n_members"):
        predict(model, np.zeros((1, 64, 64), dtype=np.float32), n_members=0)


def test_train_checkpoints_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    monkeypatch.setattr(
        gan, "build_generator",
        lambda: gan.UNetBackbone(channels=(8, 16, 32, 64), noise_inject=True),
    )
    train_arrays = np.random.default_rng(1).uniform(0, 3, (2, 64, 64)).astype(np.float32)
    val_arrays = np.random.default_rng(2).uniform(0, 3, (2, 64, 64)).astype(np.float32)
    paths.data_dir().mkdir(parents=True)
    np.save(paths.split_file("X", "train"), train_arrays)
    np.save(paths.split_file("Y", "train"), train_arrays)
    np.save(paths.split_file("t", "train"), np.arange(2).astype("datetime64[h]"))
    np.save(paths.idx_train_path(), np.arange(2))
    np.save(paths.split_file("X", "val"), val_arrays)
    np.save(paths.split_file("Y", "val"), val_arrays)
    np.save(paths.split_file("t", "val"), np.arange(2).astype("datetime64[h]"))
    np.save(paths.eval_idx_path("val"), np.arange(2))

    cfg = gan.load_config(
        batch_size=2, max_epochs=1, max_steps=1, num_workers=0, amp=False,
        n_members=2, predict_batch=2, critic_base_channels=4,
    )
    first = gan.train(cfg)
    assert first["step"] == 1
    assert (paths.checkpoint_dir("gan") / "last.pt").exists()
    assert (paths.checkpoint_dir("gan") / "best.pt").exists()
    assert np.isfinite(first["history"][0]["val_wet_spread"])

    resumed = gan.train({**cfg, "max_epochs": 2, "max_steps": 2})

    assert resumed["step"] == 2
    assert resumed["epoch"] == 2
    assert len(resumed["history"]) == 2
# done
