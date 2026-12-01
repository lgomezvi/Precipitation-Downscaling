"""Shared U-Net backbone used by all three models (CLAUDE.md section 4). Owner: T1.

Channels 32, 64, 128, 256. Three downsamples (64 -> 8). GroupNorm, SiLU. ~7M params.
Optional hooks: timestep embedding (diffusion), noise injection per scale (GAN).
"""


class UNetBackbone:  # TODO(T1): subclass torch.nn.Module
    def __init__(self, in_ch: int = 1, out_ch: int = 1, channels=(32, 64, 128, 256),
                 time_embed: bool = False, noise_inject: bool = False):
        raise NotImplementedError

    def forward(self, x, t=None, noise=None):
        raise NotImplementedError
