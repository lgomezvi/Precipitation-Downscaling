"""Metrics, all on mm/h (CLAUDE.md section 4, Evaluation). Owner: T1.

Shapes: pred (N, M, 64, 64), truth (N, 64, 64). Deterministic models use M = 1.
"""
import numpy as np


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    """RMSE of the ensemble mean."""
    raise NotImplementedError


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    """MAE of the ensemble mean."""
    raise NotImplementedError


def bias(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean prediction minus mean truth."""
    raise NotImplementedError


def crps(pred: np.ndarray, truth: np.ndarray) -> float:
    """Fair CRPS: mean_i |x_i - y| - sum_{i,j} |x_i - x_j| / (2 M (M - 1)). Equals MAE when M = 1."""
    raise NotImplementedError


def csi(pred: np.ndarray, truth: np.ndarray, threshold: float) -> float:
    """CSI on the ensemble mean at threshold mm/h (used at 1, 5, 10)."""
    raise NotImplementedError


def power_spectrum(fields: np.ndarray):
    """Radially averaged power spectrum of (N, 64, 64). Returns (wavenumber, power)."""
    raise NotImplementedError


def rank_hist(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Rank histogram, generative models only. Length M + 1."""
    raise NotImplementedError
