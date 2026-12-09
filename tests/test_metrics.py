"""Unit tests for aml.metrics against brute-force references."""
import numpy as np
import pytest

from aml import metrics


def brute_crps(pred, truth):
    m = pred.shape[1]
    skill = np.abs(pred - truth[:, None]).mean(1)
    pairs = np.abs(pred[:, :, None] - pred[:, None, :]).sum((1, 2))
    return (skill - pairs / (2 * m * (m - 1))).mean()


def test_crps_matches_brute_force(rng, fake_mmh):
    pred = fake_mmh[:, None] + rng.normal(0, 1, (4, 10, 64, 64)).astype(np.float32)
    assert metrics.crps(pred, fake_mmh) == pytest.approx(brute_crps(pred, fake_mmh), rel=1e-4)


def test_crps_equals_mae_for_deterministic(rng, fake_mmh):
    pred = rng.random((4, 1, 64, 64)).astype(np.float32)
    assert metrics.crps(pred, fake_mmh) == pytest.approx(metrics.mae(pred, fake_mmh))


def test_perfect_forecast(fake_mmh):
    pred = np.repeat(fake_mmh[:, None], 3, axis=1)
    for f in (metrics.rmse, metrics.mae, metrics.bias, metrics.crps):
        assert f(pred, fake_mmh) == pytest.approx(0, abs=1e-6)
    assert metrics.csi(pred, fake_mmh, 1.0) == 1.0


def test_rmse_mae_bias_values():
    truth = np.zeros((1, 2, 2), np.float32)
    pred = np.array([[[[1, 1], [1, 3]]]], np.float32)
    assert metrics.mae(pred, truth) == pytest.approx(1.5)
    assert metrics.rmse(pred, truth) == pytest.approx(np.sqrt(3.0))
    assert metrics.bias(pred, truth) == pytest.approx(1.5)


def test_csi_counts():
    truth = np.array([[[0, 2], [2, 0]]], np.float32)
    pred = np.array([[[[2, 2], [0, 0]]]], np.float32)  # 1 hit, 1 miss, 1 false alarm
    assert metrics.csi(pred, truth, 1.0) == pytest.approx(1 / 3)
    assert np.isnan(metrics.csi(pred * 0, truth * 0, 1.0))


def test_power_spectrum_shapes_and_smoothing(rng):
    noise = rng.normal(size=(4, 64, 64))
    k, p = metrics.power_spectrum(noise)
    assert k.tolist() == list(range(1, 33)) and p.shape == (32,)
    smooth = (noise + np.roll(noise, 1, 1) + np.roll(noise, 1, 2) + np.roll(noise, (1, 1), (1, 2))) / 4
    _, ps = metrics.power_spectrum(smooth)
    assert ps[-1] < p[-1]  # smoothing removes small-scale power


def test_rank_hist_calibrated(rng):
    truth = rng.normal(size=(4, 64, 64)).astype(np.float32)
    pred = rng.normal(size=(4, 10, 64, 64)).astype(np.float32)
    h = metrics.rank_hist(pred, truth)
    assert h.shape == (11,) and h.sum() == pytest.approx(1)
    assert np.all(np.abs(h - 1 / 11) < 0.02)


def test_rank_hist_ties_spread():
    h = metrics.rank_hist(np.zeros((4, 10, 64, 64)), np.zeros((4, 64, 64)))
    assert h[0] < 0.2  # zeros do not all pile into rank 0


def test_summary_keys(fake_mmh):
    s = metrics.summary(fake_mmh[:, None], fake_mmh)
    assert set(s) == {"rmse", "mae", "bias", "crps", "csi_1", "csi_5", "csi_10"}


def test_shape_check(fake_mmh):
    with pytest.raises(ValueError):
        metrics.rmse(fake_mmh, fake_mmh)
# done
