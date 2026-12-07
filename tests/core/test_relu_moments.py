"""The ReLU and Heaviside moment maps and the diagonal linear layer against Monte Carlo.

EXACT must reproduce the Gaussian moments of relu(h), h ~ N(m, v), to MC precision; DELTA must be the first-order
Taylor rule (mean relu(m), variance 1[m > 0] v); LinearLayerCVP must reproduce Var(a W^T + b) for independent Gaussian
a, W, b. Used by the UCI regression experiments (experiments/uci/).
"""
import pytest
import torch
from torch import nn

from cvp.models.cvp.activations import ActivationFunctionCVP, Heaviside
from cvp.models.cvp.config import ActivationMethod, config
from cvp.models.cvp.linear import LinearLayerCVP
from cvp.models.cvp.pair import ParamPair

N_MC = 1_000_000
ATOL = 1e-9     # the exact rule's mass beyond ~6 sd (e.g. 6e-12 at m = -2, v = 0.1) is invisible to 1e6 draws


def _relu(method, fn=None):
    previous = config.activation_method
    config.activation_method = method
    try:
        return ActivationFunctionCVP(nn.ReLU() if fn is None else fn)
    finally:
        config.activation_method = previous


def _grid():
    m, v = torch.meshgrid(torch.linspace(-3.0, 3.0, 7, dtype=torch.float64),
                            torch.tensor([1e-3, 0.1, 1.0, 4.0], dtype=torch.float64), indexing="ij")
    return m.flatten(), v.flatten()


def test_exact_relu_matches_mc():
    m, v = _grid()
    out = _relu(ActivationMethod.EXACT)(ParamPair(m.clone(), v.clone()))
    g = torch.Generator().manual_seed(0)
    draws = torch.relu(m + v.sqrt() * torch.randn(N_MC, m.numel(), generator=g, dtype=torch.float64))
    mc_m, mc_v = draws.mean(0), draws.var(0)
    se_m = (mc_v / N_MC).sqrt()
    assert ((out.mean - mc_m).abs() <= 5 * se_m + ATOL).all()
    # var of the sample variance ~ (mu4 - v^2) / N; bound by 5 SE using the draws' 4th central moment
    mu4 = ((draws - mc_m) ** 4).mean(0)
    se_v = ((mu4 - mc_v ** 2).clamp(min=0) / N_MC).sqrt()
    assert ((out.var - mc_v).abs() <= 5 * se_v + ATOL).all()


def test_delta_relu_is_first_order_taylor():
    m, v = _grid()
    out = _relu(ActivationMethod.DELTA)(ParamPair(m.clone(), v.clone()))
    assert torch.equal(out.mean, torch.relu(m))
    assert torch.equal(out.var, (m > 0).double() * v)


def test_exact_heaviside_matches_mc():
    m, v = _grid()
    act = _relu(ActivationMethod.EXACT, Heaviside())
    assert act.map_name == "heaviside_exact"
    out = act(ParamPair(m.clone(), v.clone()))
    g = torch.Generator().manual_seed(0)
    draws = Heaviside()(m + v.sqrt() * torch.randn(N_MC, m.numel(), generator=g, dtype=torch.float64))
    mc_m, mc_v = draws.mean(0), draws.var(0)
    se_m = (mc_v / N_MC).sqrt()
    assert ((out.mean - mc_m).abs() <= 5 * se_m + ATOL).all()
    mu4 = ((draws - mc_m) ** 4).mean(0)
    se_v = ((mu4 - mc_v ** 2).clamp(min=0) / N_MC).sqrt()   # 0 at p = 0.5, where the error is second order
    assert ((out.var - mc_v).abs() <= 5 * se_v + 25 * se_m ** 2 + ATOL).all()


def test_delta_heaviside_is_the_step_with_no_variance():
    m, v = _grid()
    out = _relu(ActivationMethod.DELTA, Heaviside())(ParamPair(m.clone(), v.clone()))
    assert torch.equal(out.mean, (m > 0).double())
    assert torch.equal(out.var, torch.zeros_like(v))


@pytest.mark.parametrize("seed", [0, 1])
def test_linear_layer_variance_matches_mc(seed):
    g = torch.Generator().manual_seed(seed)
    d_in, d_out, n = 6, 4, 400_000
    a_m, a_v = torch.randn(d_in, generator=g, dtype=torch.float64), torch.rand(d_in, generator=g, dtype=torch.float64)
    lin = LinearLayerCVP(d_in, d_out).double()
    with torch.no_grad():
        lin.weight.copy_(torch.randn(d_out, d_in, generator=g))
        lin.weight_var.copy_(0.2 * torch.rand(d_out, d_in, generator=g))
        lin.bias.copy_(torch.randn(d_out, generator=g))
        lin.bias_var.copy_(0.1 * torch.rand(d_out, generator=g))
    with torch.no_grad():
        out = lin(ParamPair(a_m[None], a_v[None]))
        a = a_m + a_v.sqrt() * torch.randn(n, d_in, generator=g, dtype=torch.float64)
        W = lin.weight + lin.weight_var.sqrt() * torch.randn(n, d_out, d_in, generator=g, dtype=torch.float64)
        b = lin.bias + lin.bias_var.sqrt() * torch.randn(n, d_out, generator=g, dtype=torch.float64)
        h = torch.einsum("noi,ni->no", W, a) + b
    torch.testing.assert_close(out.mean[0], h.mean(0), atol=0.02, rtol=0.01)
    torch.testing.assert_close(out.var[0], h.var(0), atol=0.02, rtol=0.02)
