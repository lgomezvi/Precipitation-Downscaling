"""Unit tests (random tensors) and fixture tests for aml.data and aml.paths."""
import numpy as np
import pytest
import torch

from aml import data, paths


def test_transform_roundtrip_numpy(fake_mmh):
    z = data.to_model_space(fake_mmh)
    assert z.min() >= 0 and z.max() <= 1
    np.testing.assert_allclose(data.from_model_space(z), fake_mmh, rtol=1e-4, atol=1e-5)


def test_transform_roundtrip_torch(fake_mmh):
    x = torch.from_numpy(fake_mmh)
    back = data.from_model_space(data.to_model_space(x))
    assert torch.allclose(back, x, rtol=1e-4, atol=1e-5)


def test_transform_endpoints():
    assert data.to_model_space(np.float32(75.0)) == pytest.approx(1.0)
    assert data.to_model_space(np.float32(500.0)) == pytest.approx(1.0)  # clipped
    assert data.from_model_space(np.float32(-0.3)) == 0.0  # clamped


def test_diffusion_space_roundtrip(fake_mmh):
    z = data.to_model_space(fake_mmh)
    u = data.to_diffusion_space(z)
    assert u.min() >= -1 and u.max() <= 1
    np.testing.assert_allclose(data.from_diffusion_space(u), z, atol=1e-6)


def test_is_wet_rule():
    y = np.zeros((3, 64, 64), np.float32)
    y[1].flat[:205] = 0.1  # 205 / 4096 = 5.005 % -> wet
    y[2].flat[:204] = 5.0  # 4.98 % -> dry
    assert data.is_wet(y).tolist() == [False, True, False]


def test_training_subset(rng):
    y = np.zeros((200, 64, 64), np.float32)
    y[:50] = 1.0  # 50 wet, 150 dry
    idx = data.training_subset(y)
    assert set(range(50)) <= set(idx.tolist())
    assert len(idx) == 50 + 15
    assert np.all(np.diff(idx) > 0)
    np.testing.assert_array_equal(idx, data.training_subset(y))  # deterministic


def test_eval_subset_val_and_test():
    t = np.arange("2023-07-10T00", "2023-07-20T00", dtype="datetime64[h]")
    y = np.ones((len(t), 64, 64), np.float32)
    idx = data.eval_subset(y, t, n_wet=10)
    flood = np.flatnonzero((t >= data.FLOOD_START) & (t <= data.FLOOD_END))
    assert len(flood) == 96
    assert set(flood.tolist()) <= set(idx.tolist())
    assert 96 <= len(idx) <= 106
    t_val = t - np.timedelta64(365, "D")  # no flood hours
    assert len(data.eval_subset(y, t_val, n_wet=10)) == 10


def test_dataset_shapes(fake_mmh):
    ds = data.DownscalingDataset(fake_mmh, fake_mmh, indices=[0, 2])
    x, y = ds[1]
    assert len(ds) == 2 and x.shape == (1, 64, 64) and x.dtype == torch.float32


def test_test_split_locked():
    with pytest.raises(PermissionError):
        data.load_split("test")


def test_paths_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("AML_ROOT", str(tmp_path))
    assert paths.preds_path("unet", "val") == tmp_path / "preds" / "unet_val.npy"
    assert paths.eval_idx_path("val") == tmp_path / "data" / "eval_idx_val.npy"


# ---------------------------------------------------------------- fixtures

def test_fixture_contract():
    X, Y, t, lat, lon = data.load_fixtures()
    assert X.shape == Y.shape == (48, 64, 64) and X.dtype == Y.dtype == np.float32
    assert lat[0] == pytest.approx(33.0) and lat[-1] == pytest.approx(39.3)  # south to north
    assert lon[0] == pytest.approx(124.5) and lon[-1] == pytest.approx(130.8)
    assert 1.0 < Y.max() <= 75.0  # mm/h, not m/h
    assert X.min() >= 0 and Y.min() >= 0


def test_july_2023_alignment():
    """2023-07-15T00 UTC: rain band over central Korea, ERA5 and PARDIG not flipped."""
    X, Y, t, lat, lon = data.load_fixtures()
    i = int(np.flatnonzero(t == np.datetime64("2023-07-15T00"))[0])
    rows, cols = np.nonzero(Y[i] >= 1.0)
    assert 36.0 < lat[rows].mean() < 38.0 and 126.5 < lon[cols].mean() < 129.0
    assert 8.0 < Y[i].max() < 20.0  # peak about 12 mm/h
    same = np.corrcoef(X[i].ravel(), Y[i].ravel())[0, 1]
    flipped = np.corrcoef(X[i].ravel(), Y[i][::-1].ravel())[0, 1]
    assert same > 0.3 and same > flipped
# done
