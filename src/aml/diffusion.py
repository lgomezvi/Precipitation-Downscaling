"""Conditional DDPM, cosine schedule, 1000 steps, v-prediction, EMA 0.999, DDIM 50 steps. Owner: T2.

Entry point: PYTHONPATH=src python -m aml.diffusion --config configs/diffusion.yaml
Must resume from checkpoints/diffusion/last.pt automatically and checkpoint every 15 min.
"""
import argparse

import numpy as np


def train(config: dict) -> None:
    raise NotImplementedError


def predict(model, x_mmh: np.ndarray, n_members: int) -> np.ndarray:
    """x_mmh: (B, 64, 64) mm/h. Returns (B, n_members, 64, 64) mm/h, float32, >= 0."""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    raise NotImplementedError(args.config)


if __name__ == "__main__":
    main()
