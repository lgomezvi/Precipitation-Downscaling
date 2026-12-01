"""Conditional GAN: backbone + noise injection, PatchGAN critic, hinge loss, spectral norm, 4-sample mean-L1 collapse guard. Owner: T3.

Entry point: PYTHONPATH=src python -m aml.gan --config configs/gan.yaml
Must resume from checkpoints/gan/last.pt automatically and checkpoint every 15 min.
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
