"""Unit tests for the shared backbone (random tensors, CPU)."""
import torch

from aml.backbone import UNetBackbone, count_params


def test_plain_shape_and_size():
    m = UNetBackbone()
    assert m(torch.randn(4, 1, 64, 64)).shape == (4, 1, 64, 64)
    assert 6.5e6 < count_params(m) < 7.5e6


def test_time_embedding_changes_output():
    torch.manual_seed(0)
    m = UNetBackbone(in_ch=2, time_embed=True).eval()
    x = torch.randn(4, 2, 64, 64)
    a, b = m(x, torch.zeros(4)), m(x, torch.full((4,), 500.0))
    assert a.shape == (4, 1, 64, 64) and not torch.allclose(a, b)


def test_noise_injection_gives_different_samples():
    torch.manual_seed(0)
    m = UNetBackbone(noise_inject=True).eval()
    for p in m.modules():  # weights start at 0; nudge them so noise matters
        if p.__class__.__name__ == "NoiseInjection":
            p.weight.data.fill_(0.5)
    x = torch.randn(2, 1, 64, 64)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.allclose(m(x, generator=g1), m(x, generator=g2))
    assert not torch.allclose(m(x), m(x))


def test_backward():
    m = UNetBackbone()
    m(torch.randn(2, 1, 64, 64)).mean().backward()
    assert m.inp.weight.grad is not None
# done
