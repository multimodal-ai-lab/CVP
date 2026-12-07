"""`LoRALinearCVP`'s rank-covariance rule (`config.lora_rank_covariance`), checked against Monte Carlo.

    base_var  = x_v @ W_base^2            exact
    cross_var = x_v @ (2 W_base dW_mean)  exact (dW independent of x, so only dW's MEAN enters)
    lora_var  = Var(dW x)                 exact once the r x r covariance of z = A x is carried

The rule is exact for a diagonal posterior and a diagonal input, equals the rank-independent rule at r = 1,
and equals the merged weight W + s B A with element-wise variances when B has no posterior variance (BLoB).
"""
import pytest
import torch

from cvp.models.cvp.config import config
from cvp.models.cvp.linear import LoRALinearCVP
from cvp.models.cvp.pair import ParamPair

B, IN, OUT, R, SCALING = 6, 16, 8, 4, 0.5
DRAWS, CHUNK = 1_000_000, 25_000
EXACT_TOL = 5e-3      # a rule with no approximation left: MC noise is ~1.4e-3 at DRAWS


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _setup(seed: int = 0, input_var: float = 0.2, weight_var: float = 0.05, rank: int = R):
    """Means, per-element variances and a layer. Variances are Uniform(0, x) so dims differ."""
    g = torch.Generator().manual_seed(seed)
    d = dict(dtype=torch.float64, generator=g)
    t = dict(dtype=torch.float64)
    W  = torch.randn(OUT, IN, **d)
    Am = torch.randn(rank, IN, **d) * 0.3
    Bm = torch.randn(OUT, rank, **d) * 0.3
    Av = torch.rand(rank, IN, **d) * weight_var
    Bv = torch.rand(OUT, rank, **d) * weight_var
    xm = torch.randn(B, IN, **d)
    xv = torch.rand(B, IN, **d) * input_var
    layer = LoRALinearCVP(W, Am, Bm, Av, Bv, SCALING, bias=torch.randn(OUT, **d))
    return layer.to(torch.float64), ParamPair(xm, xv), t


def _mc_var(layer, inp, draw_weights, seed: int = 0) -> torch.Tensor:
    """Sample x and the LoRA weights, push through y = (W + s B A) x + bias, return Var[y].

    `draw_weights(gen)` returns one (A, B) pair per chunk with leading dim CHUNK.
    """
    g = torch.Generator().manual_seed(seed)
    acc_m = torch.zeros(B, OUT, dtype=torch.float64)
    acc_s = torch.zeros(B, OUT, dtype=torch.float64)
    sd = inp.var.sqrt()
    for _ in range(DRAWS // CHUNK):
        xs = inp.mean + sd * torch.randn(CHUNK, B, IN, dtype=torch.float64, generator=g)
        As, Bs = draw_weights(g)
        Ws = layer.base_weight + SCALING * (Bs @ As)                  # [CHUNK, OUT, IN]
        y  = torch.einsum("cbi,coi->cbo", xs, Ws) + layer.bias
        acc_m += y.sum(0)
        acc_s += (y ** 2).sum(0)
    mean = acc_m / DRAWS
    return acc_s / DRAWS - mean ** 2


def _diag_draws(layer, rank):
    def draw(g):
        A = layer.lora_A_mean + layer.lora_A_var.sqrt() * torch.randn(
            CHUNK, rank, IN, dtype=torch.float64, generator=g)
        Bm = layer.lora_B_mean + layer.lora_B_var.sqrt() * torch.randn(
            CHUNK, OUT, rank, dtype=torch.float64, generator=g)
        return A, Bm
    return draw


@pytest.mark.slow
@pytest.mark.parametrize("input_var,weight_var", [(0.2, 0.05), (1.0, 0.01)])
def test_rank_covariance_is_exact(monkeypatch, input_var, weight_var):
    """Carrying the r x r covariance of z = A x leaves no approximation for a diagonal input."""
    monkeypatch.setattr(config, "lora_rank_covariance", True)
    layer, inp, _ = _setup(input_var=input_var, weight_var=weight_var)
    assert _rel(layer(inp, var_scale=1.0).var, _mc_var(layer, inp, _diag_draws(layer, R))) < EXACT_TOL


def test_rank_covariance_equals_diag_at_rank_one(monkeypatch):
    layer, inp, _ = _setup(rank=1)
    chained = layer(inp, var_scale=1.0).var
    monkeypatch.setattr(config, "lora_rank_covariance", True)
    assert torch.allclose(layer(inp, var_scale=1.0).var, chained, rtol=1e-12)


def test_rank_covariance_is_the_collapsed_weight_for_a_deterministic_B(monkeypatch):
    """B without posterior variance (BLoB): the exact rule equals W + s B A with element-wise variances."""
    monkeypatch.setattr(config, "lora_rank_covariance", True)
    layer, inp, _ = _setup()
    layer.lora_B_var.zero_()
    Am, Bm, Av = layer.lora_A_mean, layer.lora_B_mean, layer.lora_A_var
    dWv = SCALING ** 2 * ((Bm ** 2) @ Av)
    collapsed = (inp.var @ ((layer.base_weight + SCALING * (Bm @ Am)) ** 2).T + (inp.var + inp.mean ** 2) @ dWv.T)
    assert torch.allclose(layer(inp, var_scale=1.0).var, collapsed, rtol=1e-10)
