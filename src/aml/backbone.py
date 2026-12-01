"""Shared U-Net backbone used by all three models (CLAUDE.md section 4). Owner: T1.

Channels 32, 64, 128, 256. Three downsamples (64 -> 32 -> 16 -> 8). GroupNorm, SiLU.
Two residual blocks per level, four at the 8 x 8 bottleneck: about 7.1M parameters.

Optional hooks, both off by default so the U-Net baseline is the plain network:
- time_embed=True (diffusion): forward(x, t) takes t of shape (B,), any float scale
  (e.g. step index); a sinusoidal embedding is added inside every residual block.
- noise_inject=True (GAN): every residual block adds per-pixel Gaussian noise scaled by
  a learned per-channel weight (StyleGAN style). Pass a torch.Generator for repeatable
  samples.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, c)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class NoiseInjection(nn.Module):
    """x + w * noise, with one learned weight per channel (starts at 0)."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, generator=None):
        noise = torch.randn(x.shape[0], 1, *x.shape[2:], device=x.device,
                            dtype=x.dtype, generator=generator)
        return x + self.weight * noise


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, emb_dim: int = 0, noise: bool = False):
        super().__init__()
        self.norm1, self.conv1 = _norm(c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = _norm(c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out) if emb_dim else None
        self.noise = NoiseInjection(c_out) if noise else None
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb=None, generator=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(F.silu(emb))[:, :, None, None]
        if self.noise is not None:
            h = self.noise(h, generator)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNetBackbone(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, channels=(32, 64, 128, 256),
                 time_embed: bool = False, noise_inject: bool = False):
        super().__init__()
        self.time_embed = time_embed
        emb_dim = 4 * channels[0] if time_embed else 0
        if time_embed:
            self.emb_mlp = nn.Sequential(nn.Linear(channels[0], emb_dim), nn.SiLU(),
                                         nn.Linear(emb_dim, emb_dim))

        def blocks(c_in, c_out, n=2):
            return nn.ModuleList([ResBlock(c_in if k == 0 else c_out, c_out, emb_dim,
                                           noise_inject) for k in range(n)])

        self.inp = nn.Conv2d(in_ch, channels[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pools = nn.ModuleList()
        c_prev = channels[0]
        for i, c in enumerate(channels[:-1]):
            self.down.append(blocks(c_prev, c))
            self.pools.append(nn.Conv2d(c, channels[i + 1], 3, stride=2, padding=1))
            c_prev = channels[i + 1]
        self.mid = blocks(c_prev, channels[-1], n=4)  # deeper bottleneck at 8 x 8
        self.ups = nn.ModuleList()
        self.up = nn.ModuleList()
        for i in reversed(range(len(channels) - 1)):
            c = channels[i]
            self.ups.append(nn.ConvTranspose2d(channels[i + 1], c, 2, stride=2))
            self.up.append(blocks(2 * c, c))
        self.out = nn.Sequential(_norm(channels[0]), nn.SiLU(),
                                 nn.Conv2d(channels[0], out_ch, 3, padding=1))

    def forward(self, x, t=None, generator=None):
        emb = None
        if self.time_embed:
            if t is None:
                raise ValueError("time_embed=True needs t")
            emb = self.emb_mlp(timestep_embedding(t, self.inp.out_channels))

        def run(blks, h):
            for b in blks:
                h = b(h, emb, generator)
            return h

        h = self.inp(x)
        skips = []
        for blks, pool in zip(self.down, self.pools):
            h = run(blks, h)
            skips.append(h)
            h = pool(h)
        h = run(self.mid, h)
        for upsample, blks in zip(self.ups, self.up):
            h = upsample(h)
            h = run(blks, torch.cat([h, skips.pop()], dim=1))
        return self.out(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
