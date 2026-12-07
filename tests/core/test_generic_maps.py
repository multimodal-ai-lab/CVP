"""The generic maps of cvp.models.cvp.generic against closed forms and Monte Carlo, and the custom samplers
(LayerNorm, attention) that run through its sampled map."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.activations import ActivationFunctionCVP
from cvp.models.cvp.attention import attention_moments
from cvp.models.cvp.config import (
    AttentionVarianceStrategy,
    LayerNormMethod,
    MapConfig,
    config,
)
from cvp.models.cvp.generic import (
    DeltaModuleCVP,
    ElementwiseCVP,
    SampledModuleCVP,
    VarianceScale,
    random_params,
    sampled_moments,
    variance_scales,
)
from cvp.models.cvp.norms import FilterResponseNormCVP, LayerNormCVP
from cvp.models.cvp.pair import ParamPair

MEANS = (-2.0, 0.0, 1.5)
STDS = (0.3, 1.0, 2.0)


def grid() -> ParamPair:
    mean, std = torch.meshgrid(torch.tensor(MEANS, dtype=torch.float64), torch.tensor(STDS, dtype=torch.float64),
        indexing="ij")
    return ParamPair(mean.flatten(), std.flatten() ** 2)


def test_quadrature_is_exact_for_a_polynomial():
    x = grid()
    y = ElementwiseCVP(lambda t: t ** 2, nodes=8)(x)
    assert torch.allclose(y.mean, x.mean ** 2 + x.var, atol=1e-10)
    assert torch.allclose(y.var, 2 * x.var ** 2 + 4 * x.mean ** 2 * x.var, atol=1e-9)


@pytest.mark.parametrize("fn", [F.silu, F.softplus, F.mish, torch.tanh], ids=["silu", "softplus", "mish", "tanh"])
def test_quadrature_matches_monte_carlo(fn):
    x = grid()
    y = ElementwiseCVP(fn, nodes=64)(x)
    torch.manual_seed(0)
    draws = fn(x.mean + x.var.sqrt() * torch.randn(2_000_000, len(x.mean), dtype=torch.float64))
    assert torch.allclose(y.mean, draws.mean(0), atol=5e-3)
    assert torch.allclose(y.var, draws.var(0), rtol=2e-2, atol=1e-3)


def test_delta_is_first_order():
    x = grid()
    y = ElementwiseCVP(F.silu, method="delta")(x)
    sig = torch.sigmoid(x.mean)
    assert torch.allclose(y.mean, F.silu(x.mean))
    assert torch.allclose(y.var, (sig * (1 + x.mean * (1 - sig))) ** 2 * x.var)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        ElementwiseCVP(F.silu, method="taylor2")


def test_delta_module_agrees_with_the_elementwise_delta_rule():
    torch.manual_seed(0)
    x = ParamPair(torch.randn(3, 5, dtype=torch.float64), torch.rand(3, 5, dtype=torch.float64))
    a, b = DeltaModuleCVP(nn.SiLU())(x), ElementwiseCVP(F.silu, method="delta")(x)
    assert torch.allclose(a.mean, b.mean)
    assert torch.allclose(a.var, b.var)


def test_delta_module_handles_a_unit_mixing_layer():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3)).double()
    x = ParamPair(torch.randn(2, 5, dtype=torch.float64), 1e-4 * torch.rand(2, 5, dtype=torch.float64))
    y = DeltaModuleCVP(net)(x)
    draws = net(x.mean + x.var.sqrt() * torch.randn(200_000, 2, 5, dtype=torch.float64))
    assert torch.allclose(y.mean, draws.mean(0), atol=1e-3)
    assert torch.allclose(y.var, draws.var(0), rtol=3e-2)


def test_variance_scale_is_the_identity_at_initialisation_and_scales_the_variance():
    x = ParamPair(torch.randn(4, 3, 5), torch.rand(4, 3, 5))
    scale = VarianceScale()
    y = scale(x)
    assert torch.equal(y.mean, x.mean) and torch.equal(y.var, x.var)
    with torch.no_grad():
        scale.log_T.fill_(math.log(1.5))                                      # T on the standard deviation
    assert torch.allclose(scale(x).var, 2.25 * x.var)                         # kappa = T^2 on the variance
    assert torch.allclose(scale.kappa, torch.tensor(2.25))


def test_variance_scale_per_channel_and_collection():
    kappa = torch.tensor([1.0, 4.0, 9.0])
    x = ParamPair(torch.randn(4, 3, 5, 5), torch.rand(4, 3, 5, 5))            # [B, C, H, W]: channels on axis 1
    model = nn.Sequential(VarianceScale(3, per_channel=True), VarianceScale())
    with torch.no_grad():
        model[0].log_T.copy_(kappa.log() / 2)
    y = model(x)
    assert torch.allclose(y.var, x.var * kappa.reshape(1, 3, 1, 1))
    last = ParamPair(torch.randn(4, 7, 3), torch.rand(4, 7, 3))             # channels last
    per = VarianceScale(3, per_channel=True)
    with torch.no_grad():
        per.log_T.copy_(kappa.log() / 2)
    assert torch.allclose(per(last).var, last.var * kappa)
    assert len(variance_scales(model)) == 2
    y.var.sum().backward()
    assert model[0].log_T.grad is not None and model[1].log_T.grad is not None


def test_variance_scale_offset_modes():
    x = ParamPair(torch.randn(4, 6, dtype=torch.float64), torch.rand(4, 6, dtype=torch.float64) + 0.1)
    t, b = 1.5, F.softplus(torch.tensor(0.3, dtype=torch.float64))
    scale = VarianceScale().double()
    scale.mode, scale.log_T = "offset", nn.Parameter(torch.tensor([0.3], dtype=torch.float64))
    assert torch.allclose(scale(x).var, x.var + b)
    scale.mode, scale.log_T = "affine", nn.Parameter(torch.tensor([math.log(t), 0.3], dtype=torch.float64))
    assert torch.allclose(scale(x).var, t ** 2 * x.var + b)
    scale.mode = "affstd"
    assert torch.allclose(scale(x).var, (t * x.var.sqrt() + b) ** 2, rtol=1e-9)


# ── the delta and sampled maps over the input and the weights ────────────────

def _pair(*shape, var=1.0) -> ParamPair:
    return ParamPair(torch.randn(*shape, dtype=torch.float64), var * torch.rand(*shape, dtype=torch.float64))


def _with_var(module: nn.Module, var: float) -> nn.Module:
    """`module` in float64 with a `<name>_var` partner of `var` * U(0, 1) for each parameter."""
    module = module.double()
    for sub in module.modules():
        for name, p in list(sub.named_parameters(recurse=False)):
            setattr(sub, f"{name}_var", var * torch.rand_like(p.detach()))
    return module


def _draw(p: ParamPair, n: int, shape=()) -> torch.Tensor:
    return p.mean + p.var.sqrt() * torch.randn(n, *shape, *p.mean.shape, dtype=p.mean.dtype)


def _mc(fn, x: ParamPair, params: dict, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference MC without torch.func: a fresh weight draw per input and draw, the module run by hand."""
    batch = x.mean.shape[0]
    xs = _draw(x, n)
    ps = {k: _draw(p, n, (batch,)) for k, p in params.items()}
    out = torch.stack([fn({k: v[:, b] for k, v in ps.items()}, xs[:, b]) for b in range(batch)], 1)
    return out.mean(0), out.var(0)


def _linear_exact(layer: nn.Module, x: ParamPair) -> ParamPair:
    """The exact moments of x W^T + b for independent Gaussian x, W, b."""
    var = x.var @ (layer.weight ** 2 + layer.weight_var).T + x.mean ** 2 @ layer.weight_var.T + layer.bias_var
    return ParamPair(x.mean @ layer.weight.T + layer.bias, var)


def test_random_params_reads_the_var_partners():
    net = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 2))
    net[1].weight_var = torch.ones(2, 2)
    assert list(random_params(net)) == ["1.weight"]


def test_delta_drops_only_the_product_term_of_a_linear_layer():
    torch.manual_seed(0)
    layer = _with_var(nn.Linear(6, 4), 0.1)
    x = _pair(3, 6)
    y = DeltaModuleCVP(layer)(x)
    exact = _linear_exact(layer, x)
    assert torch.allclose(y.mean, exact.mean)
    assert torch.allclose(y.var, exact.var - x.var @ layer.weight_var.T)     # the gap: Var(W) Var(x)


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "per_input"])
def test_sampled_linear_layer_matches_the_exact_moments(shared):
    torch.manual_seed(0)
    layer = _with_var(nn.Linear(6, 4), 0.1)
    x = _pair(3, 6)
    y = SampledModuleCVP(layer, n_samples=40_000, chunk=7_000, shared=shared)(x)
    exact = _linear_exact(layer, x)
    assert torch.allclose(y.mean, exact.mean, atol=3e-2)
    assert torch.allclose(y.var, exact.var, rtol=3e-2)


def test_sampled_chunks_merge_to_the_moments_of_all_draws():
    x = _pair(2, 5)
    torch.manual_seed(0)
    y = sampled_moments(lambda p, v: v, (x,), {}, 10, chunk=4)
    torch.manual_seed(0)
    draws = torch.cat([x.mean + x.var.sqrt() * torch.randn(s, 2, 5, dtype=torch.float64) for s in (4, 4, 2)])
    assert torch.allclose(y.mean, draws.mean(0)) and torch.allclose(y.var, draws.var(0))


MODULES = {   # name -> (module, the same function by hand on one input's draws [n, ...], input shape)
    "mlp": (lambda: nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3)),
        lambda p, v: torch.einsum("nj,noj->no", torch.tanh(torch.einsum("ni,nji->nj", v, p["0.weight"]) + p["0.bias"]),
            p["2.weight"]) + p["2.bias"], (2, 5)),
    "layernorm": (lambda: nn.LayerNorm(6),
        lambda p, v: F.layer_norm(v, (6,)) * p["weight"][:, None] + p["bias"][:, None], (2, 3, 6)),
    "prelu": (lambda: nn.PReLU(4),   # one slope per channel (axis 1)
        lambda p, v: torch.where(v > 0, v, p["weight"][:, :, None] * v), (3, 4, 2)),
}


def _module_case(name: str, var_x: float, var_w: float):
    make, by_hand, shape = MODULES[name]
    torch.manual_seed(0)
    module = _with_var(make(), var_w)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn_like(p))
    return module, by_hand, _pair(*shape, var=var_x)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(MODULES))
def test_sampled_map_matches_monte_carlo_with_weight_variance(name):
    module, by_hand, x = _module_case(name, 0.5, 0.05)
    y = SampledModuleCVP(module, n_samples=100_000, chunk=25_000, shared=False)(x)
    torch.manual_seed(1)
    mc_mean, mc_var = _mc(by_hand, x, random_params(module), 100_000)
    assert torch.allclose(y.mean, mc_mean, atol=2e-2)
    assert torch.allclose(y.var, mc_var, rtol=3e-2, atol=1e-3)


@pytest.mark.parametrize("name", ["mlp", "layernorm"])
def test_delta_map_matches_monte_carlo_at_small_variance(name):
    module, by_hand, x = _module_case(name, 1e-4, 1e-4)
    y = DeltaModuleCVP(module)(x)
    torch.manual_seed(1)
    mc_mean, mc_var = _mc(by_hand, x, random_params(module), 20_000)
    assert torch.allclose(y.mean, mc_mean, atol=1e-3)
    assert torch.allclose(y.var, mc_var, rtol=5e-2, atol=1e-7)


def test_delta_map_of_prelu_is_first_order_in_input_and_slope():
    torch.manual_seed(0)
    prelu = _with_var(nn.PReLU(), 0.2)
    x = _pair(4, 6)
    a, va = prelu.weight, prelu.weight_var
    slope = torch.where(x.mean > 0, 1.0, a)
    expected = slope ** 2 * x.var + x.mean.clamp(max=0) ** 2 * va
    y = DeltaModuleCVP(prelu, elementwise=True)(x)   # per-input jacrev: torch's PReLU backward fails under vmap
    assert torch.allclose(y.mean, prelu(x.mean)) and torch.allclose(y.var, expected)


@pytest.mark.slow   # the first ActivationFunctionCVP imports transformers
def test_activation_without_a_map_uses_the_generic_delta_map_in_inference_mode():
    x = _pair(3, 5)
    act = ActivationFunctionCVP(nn.SiLU())
    assert act.map_name == "autograd_delta"
    with torch.inference_mode():
        y = act(ParamPair(x.mean.clone(), x.var.clone()))
    expected = ElementwiseCVP(F.silu, method="delta")(x)
    assert torch.allclose(y.mean, expected.mean) and torch.allclose(y.var, expected.var)


# ── the custom samplers routed through sampled_moments, against MC by hand ──

def _ln_cvp(d: int) -> LayerNormCVP:
    ln = LayerNormCVP(d).double()
    with torch.no_grad():
        ln.weight.add_(0.3 * torch.randn(d, dtype=torch.float64))
        ln.bias.add_(0.3 * torch.randn(d, dtype=torch.float64))
        ln.weight_var.copy_(0.05 * torch.rand(d, dtype=torch.float64))
        ln.bias_var.copy_(0.05 * torch.rand(d, dtype=torch.float64))
    return ln


def _sampling(**fields) -> MapConfig:
    return MapConfig(**{**vars(config), **fields})


def _moments_close(y: ParamPair, mc_mean: torch.Tensor, mc_var: torch.Tensor):
    assert torch.allclose(y.mean, mc_mean, atol=2e-2)
    assert torch.allclose(y.var, mc_var, rtol=5e-2, atol=2e-3)


N_DRAWS = 20_000


def test_layernorm_sampling_matches_monte_carlo():
    torch.manual_seed(0)
    ln = _ln_cvp(6)
    ln.set_maps(_sampling(layernorm_method=LayerNormMethod.SAMPLING, layernorm_samples=N_DRAWS))
    x = _pair(2, 3, 6, var=0.5)
    y = ln(x)
    torch.manual_seed(1)
    xs, w, b = _draw(x, N_DRAWS), _draw(ParamPair(ln.weight, ln.weight_var), N_DRAWS), _draw(
        ParamPair(ln.bias, ln.bias_var), N_DRAWS)
    out = F.layer_norm(xs, (6,)) * w[:, None, None] + b[:, None, None]
    _moments_close(y, out.mean(0), out.var(0))


def test_frn_sampling_matches_monte_carlo():
    torch.manual_seed(0)
    n = 100_000   # the FRN statistic over a 4 x 4 map is heavy-tailed: 20k draws leave about 2e-2 of MC noise
    frn = FilterResponseNormCVP(3).double()
    with torch.no_grad():
        frn.gamma.add_(0.3 * torch.randn(1, 3, 1, 1, dtype=torch.float64))
        frn.gamma_var.copy_(0.05 * torch.rand(1, 3, 1, 1, dtype=torch.float64))
        frn.beta_var.copy_(0.05 * torch.rand(1, 3, 1, 1, dtype=torch.float64))
    frn.set_maps(_sampling(layernorm_method=LayerNormMethod.SAMPLING, layernorm_samples=n))
    x = _pair(2, 3, 4, 4, var=0.2)
    y = frn(x)
    torch.manual_seed(1)
    xs = _draw(x, n)
    g, b = _draw(ParamPair(frn.gamma, frn.gamma_var), n), _draw(ParamPair(frn.beta, frn.beta_var), n)
    out = g * xs / (xs.pow(2).mean(dim=(3, 4), keepdim=True) + frn.eps).sqrt() + b
    _moments_close(y, out.mean(0), out.var(0))


@pytest.mark.parametrize("self_attention", [True, False])
def test_attention_sampling_matches_monte_carlo(self_attention):
    torch.manual_seed(0)
    B, N, D, H = 2, 4, 6, 2
    x = _pair(B, N, D, var=0.2)
    x_kv = x if self_attention else ParamPair(x.mean.clone(), x.var.clone())   # cross: the same moments, own draws
    W = [ParamPair(torch.randn(D, D, dtype=torch.float64) / D ** 0.5, 0.01 * torch.rand(D, D, dtype=torch.float64))
        for _ in range(3)]
    b = [_pair(D, var=0.01) for _ in range(3)]
    scale = (D // H) ** -0.5
    y = attention_moments(x, x_kv, W[0], b[0], W[1], b[1], W[2], b[2], H, scale,
        strategy=AttentionVarianceStrategy.SAMPLING, maps=_sampling(attention_samples=N_DRAWS))
    torch.manual_seed(1)
    xq = _draw(x, N_DRAWS)
    xkv = xq if self_attention else _draw(x, N_DRAWS)   # self-attention: one input draw feeds Q, K and V
    proj = lambda v, i: torch.einsum("sbnd,sed->sbne", v, _draw(W[i], N_DRAWS)) + _draw(b[i], N_DRAWS)[:, None, None]
    heads = lambda t: t.reshape(N_DRAWS, B, N, H, D // H).transpose(2, 3)
    Q, K, V = heads(proj(xq, 0)), heads(proj(xkv, 1)), heads(proj(xkv, 2))
    out = (F.softmax(Q @ K.transpose(-2, -1) * scale, -1) @ V).transpose(2, 3).reshape(N_DRAWS, B, N, D)
    _moments_close(y, out.mean(0), out.var(0))
