"""Metrics, all on mm/h (CLAUDE.md section 4, Evaluation). Owner: T1.

Shapes: pred (N, M, H, W) ensemble, truth (N, H, W). Deterministic models use M = 1.
All functions are plain numpy and work on any N (tests use N = 4).
"""
import numpy as np

CSI_THRESHOLDS = (1.0, 5.0, 10.0)


def _check(pred, truth):
    pred, truth = np.asarray(pred, dtype=np.float32), np.asarray(truth, dtype=np.float32)
    if pred.ndim != 4 or pred.shape[0] != truth.shape[0] or pred.shape[2:] != truth.shape[1:]:
        raise ValueError(f"expected pred (N, M, H, W) and truth (N, H, W), got "
                         f"{pred.shape} and {truth.shape}")
    return pred, truth


def rmse(pred, truth) -> float:
    """RMSE of the ensemble mean."""
    pred, truth = _check(pred, truth)
    return float(np.sqrt(np.mean((pred.mean(1) - truth) ** 2)))


def mae(pred, truth) -> float:
    """MAE of the ensemble mean."""
    pred, truth = _check(pred, truth)
    return float(np.mean(np.abs(pred.mean(1) - truth)))


def bias(pred, truth) -> float:
    """Mean prediction minus mean truth."""
    pred, truth = _check(pred, truth)
    return float(pred.mean() - truth.mean())


def crps(pred, truth) -> float:
    """Fair CRPS: mean_i |x_i - y| - sum_{i,j} |x_i - x_j| / (2 M (M - 1)).

    The pair sum uses the sorted-members identity sum_{i,j}|x_i - x_j| =
    2 * sum_k (2k - M - 1) x_(k), so memory stays O(N M H W). Equals MAE when M = 1.
    """
    pred, truth = _check(pred, truth)
    m = pred.shape[1]
    skill = np.abs(pred - truth[:, None]).mean(1)
    if m == 1:
        return float(skill.mean())
    xs = np.sort(pred, axis=1)
    k = np.arange(1, m + 1, dtype=np.float32).reshape(1, m, 1, 1)
    pair_sum = 2.0 * ((2 * k - m - 1) * xs).sum(1)
    return float((skill - pair_sum / (2 * m * (m - 1))).mean())


def csi(pred, truth, threshold: float) -> float:
    """Critical success index on the ensemble mean: hits / (hits + misses + false alarms).

    Event = value >= threshold, pooled over all pixels and hours. NaN if no events at all.
    """
    pred, truth = _check(pred, truth)
    p, o = pred.mean(1) >= threshold, truth >= threshold
    hits = np.sum(p & o)
    denom = hits + np.sum(~p & o) + np.sum(p & ~o)
    return float(hits / denom) if denom else float("nan")


def power_spectrum(fields):
    """Radially averaged power spectrum of (N, H, W) square fields, averaged over N.

    Returns (wavenumber, power) for integer wavenumbers 1 .. H // 2 (cycles per domain;
    wavelength = 6.4 deg / k on our grid).
    """
    f = np.asarray(fields, dtype=np.float64)
    n = f.shape[-1]
    power = (np.abs(np.fft.fft2(f)) ** 2).mean(0) / n**4
    k = np.fft.fftfreq(n) * n
    kr = np.rint(np.hypot(*np.meshgrid(k, k, indexing="ij"))).astype(int)
    wavenumber = np.arange(1, n // 2 + 1)
    radial = np.array([power[kr == w].mean() for w in wavenumber])
    return wavenumber, radial


def rank_hist(pred, truth, seed: int = 42) -> np.ndarray:
    """Rank histogram (length M + 1, sums to 1). Generative models only.

    Rank = number of members below the truth. Ties (common: many exact zeros) are broken
    at random, otherwise dry pixels would all pile into rank 0.
    """
    pred, truth = _check(pred, truth)
    m = pred.shape[1]
    below = (pred < truth[:, None]).sum(1)
    ties = (pred == truth[:, None]).sum(1)
    rng = np.random.default_rng(seed)
    rank = below + np.floor(rng.random(below.shape) * (ties + 1)).astype(int)
    hist = np.bincount(rank.ravel(), minlength=m + 1).astype(np.float64)
    return hist / hist.sum()


def summary(pred, truth) -> dict:
    """The per-subset block of the metrics JSON: rmse, mae, bias, crps, csi_1/5/10."""
    out = {"rmse": rmse(pred, truth), "mae": mae(pred, truth), "bias": bias(pred, truth),
           "crps": crps(pred, truth)}
    for th in CSI_THRESHOLDS:
        out[f"csi_{int(th)}"] = csi(pred, truth, th)
    return out
