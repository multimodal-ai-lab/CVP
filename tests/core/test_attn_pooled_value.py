"""The pooled-input value map (config.attention_value_covariance), checked against Monte Carlo.

With the attention map A taken from the mean queries and keys (VALUE_ONLY), one query's output is
o = sum_t A_t v_t with v_t = W_V x_t + b. Every token shares the same noisy W_V and b, so

    Var(o_j) = sum_i (sum_t A_t mu_ti)^2 Var(W_ji) + Var(b_j)                       shared weight / bias noise
            + sum_t A_t^2 sum_i (E[W_ji]^2 + Var(W_ji)) Var(x_ti)                   token input noise (independent)

The default map treats the value rows as independent across tokens: sum_t A_t^2 Var(v_t), which undercounts the
first line. MC here samples W_V, b_V once per draw and every token's input independently, with A held fixed.
"""
import pytest
import torch

from cvp.models.cvp.attention import attention_moments
from cvp.models.cvp.config import AttentionVarianceStrategy, config
from cvp.models.cvp.pair import ParamPair

B, N, D, H, DRAWS, CHUNK = 2, 7, 12, 3, 400_000, 20_000
MC_TOL = 0.02          # relative error allowed per output unit (the MC noise of a variance from DRAWS draws is ~0.2 %)


@pytest.fixture(autouse=True)
def _setup():
    prev = (torch.get_default_dtype(), config.attention_value_covariance, config.mean_forward_mode)
    torch.set_default_dtype(torch.float64)
    config.mean_forward_mode = False
    yield
    torch.set_default_dtype(prev[0])
    config.attention_value_covariance, config.mean_forward_mode = prev[1], prev[2]


def _problem(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    x = ParamPair(r(B, N, D) + 0.5, 0.05 * r(B, N, D) ** 2)        # nonzero token means: the shared term matters
    W = {k: ParamPair(r(D, D) / D ** 0.5, 0.02 * torch.rand(D, D, generator=g) / D) for k in "qkv"}
    b = {k: ParamPair(0.1 * r(D), 0.01 * torch.rand(D, generator=g)) for k in "qkv"}
    return x, W, b


def _cvp(x, W, b, pooled: bool) -> ParamPair:
    config.attention_value_covariance = pooled
    return attention_moments(x, x, W["q"], b["q"], W["k"], b["k"], W["v"], b["v"], num_heads=H, scale=(D // H) ** -0.5,
        strategy=AttentionVarianceStrategy.VALUE_ONLY)


def _mc(x, W, b) -> tuple[torch.Tensor, torch.Tensor]:
    """MC mean and variance of the attention output: A from the means, W_V / b_V one draw per sample shared by all
    tokens, the token inputs drawn independently."""
    hd = D // H
    q = (x.mean @ W["q"].mean.T + b["q"].mean).view(B, N, H, hd).transpose(1, 2)
    k = (x.mean @ W["k"].mean.T + b["k"].mean).view(B, N, H, hd).transpose(1, 2)
    A = torch.softmax(q @ k.transpose(-1, -2) * hd ** -0.5, -1)               # (B, H, N, N), fixed
    g = torch.Generator().manual_seed(1)
    s1 = s2 = 0.0
    for _ in range(DRAWS // CHUNK):
        Wv = W["v"].mean + W["v"].var.sqrt() * torch.randn(CHUNK, D, D, generator=g)
        bv = b["v"].mean + b["v"].var.sqrt() * torch.randn(CHUNK, D, generator=g)
        xs = x.mean + x.var.sqrt() * torch.randn(CHUNK, B, N, D, generator=g)
        v = torch.einsum("sbnd,sed->sbne", xs, Wv) + bv[:, None, None]
        v = v.view(CHUNK, B, N, H, hd).transpose(2, 3)                          # (S, B, H, N, hd)
        o = (A @ v).transpose(2, 3).reshape(CHUNK, B, N, D)
        s1, s2 = s1 + o.sum(0), s2 + (o ** 2).sum(0)
    m = s1 / DRAWS
    return m, (s2 / DRAWS - m ** 2) * DRAWS / (DRAWS - 1)


@pytest.mark.slow
def test_pooled_value_matches_mc_and_default_undercounts():
    x, W, b = _problem()
    mean_mc, var_mc = _mc(x, W, b)
    old, new = _cvp(x, W, b, pooled=False), _cvp(x, W, b, pooled=True)
    assert torch.allclose(old.mean, new.mean)
    assert ((new.mean - mean_mc).abs() / var_mc.sqrt()).max() < 0.02
    rel_new = (new.var / var_mc - 1).abs().max().item()
    ratio_old = (var_mc.sum() / old.var.sum()).item()
    print(f"\npooled: max |CVP / MC - 1| {rel_new:.4f}; default: MC / CVP {ratio_old:.3f} (summed), "
        f"per-unit min {(var_mc / old.var).min():.3f}")
    assert rel_new < MC_TOL
    assert ratio_old > 1.2 and (var_mc / old.var).min() > 1 - MC_TOL


def test_pooled_value_bias_enters_once():
    """With deterministic inputs and W_V, only the shared bias noise is left: Var(o) = Var(b) exactly (sum_t A_t = 1),
    where the default map gives Var(b) sum_t A_t^2."""
    x, W, b = _problem(1)
    x = ParamPair(x.mean, torch.zeros_like(x.var))
    W["v"] = ParamPair(W["v"].mean, torch.zeros_like(W["v"].var))
    new, old = _cvp(x, W, b, pooled=True), _cvp(x, W, b, pooled=False)
    assert torch.allclose(new.var, b["v"].var.expand_as(new.var), rtol=1e-10, atol=1e-14)
    assert (old.var < new.var).all()
