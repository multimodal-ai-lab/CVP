"""tanh and SwiGLU quadrature moment maps against Monte Carlo."""
import pytest
import torch
from torch import nn

from cvp.models.cvp.activations import ActivationFunctionCVP, swiglu_moments
from cvp.models.cvp.config import ActivationMethod, config
from cvp.models.cvp.pair import ParamPair


@pytest.mark.parametrize("sigma", [0.1, 1.0, 3.0])
def test_tanh_matches_mc(sigma):
    config.activation_method = ActivationMethod.EXACT
    act = ActivationFunctionCVP(nn.Tanh())
    mu = torch.linspace(-3, 3, 13, dtype=torch.float64)
    out = act._exact(mu, torch.full_like(mu, sigma ** 2))
    x = mu + sigma * torch.randn(400_000, 13, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    mc = torch.tanh(x)
    assert ((out.mean - mc.mean(0)).abs() / mc.std(0)).max() < 0.01
    assert ((out.var - mc.var(0)).abs() / mc.var(0)).max() < 0.04   # MC noise of a saturated tail variance ~ 1 %


def test_tanh_reduces_to_delta_for_small_variance():
    config.activation_method = ActivationMethod.EXACT
    act = ActivationFunctionCVP(nn.Tanh())
    mu, v = torch.linspace(-2, 2, 9, dtype=torch.float64), torch.full((9,), 1e-8, dtype=torch.float64)
    out = act._exact(mu, v)
    torch.testing.assert_close(out.var, (1 - torch.tanh(mu) ** 2) ** 2 * v, rtol=1e-4, atol=0)


def test_swiglu_wide_gate_matches_mc():
    mu = torch.linspace(-3, 3, 7, dtype=torch.float64)
    g, u = ParamPair(mu, torch.full_like(mu, 9.0)), ParamPair(torch.ones_like(mu), torch.ones_like(mu))
    cov = torch.full_like(mu, 0.5 * 3.0)
    out = swiglu_moments(g, u, cov, "quadrature")
    gen = torch.Generator().manual_seed(1)
    zg, ze = torch.randn(400_000, 7, dtype=torch.float64, generator=gen), torch.randn(400_000, 7, dtype=torch.float64, generator=gen)
    gs = mu + 3.0 * zg
    us = 1.0 + 0.5 * zg + (1 - 0.25) ** 0.5 * ze
    mc = torch.nn.functional.silu(gs) * us
    assert ((out.var - mc.var(0)).abs() / mc.var(0)).max() < 0.02
