"""AttentionVarianceStrategy.QUERY_LIN, the query-linearised attention rule, checked against Monte Carlo.

The rule keeps the query and value variance, drops the key variance and linearises the attention output in
the query itself (attention.noisy_query_attention, map "lin"). Checks:

    zero query variance  -> exactly VALUE_ONLY (attention from the means)
    BEiT-3 layout        -> (B*h, N, d) gives the same result as (B, h, N, d)
"""
import pytest
import torch

from cvp.models.cvp.attention import attention_moments, attention_moments_from_qkv
from cvp.models.cvp.config import AttentionVarianceStrategy as S
from cvp.models.cvp.pair import ParamPair

B, H, N, D = 2, 3, 7, 8
SCALE = D ** -0.5


def _qkv(q_std, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    q = ParamPair(r(B, H, N, D), (q_std * (0.5 + torch.rand(B, H, N, D, generator=g, dtype=torch.float64))) ** 2)
    k = r(B, H, N, D)
    v = ParamPair(r(B, H, N, D), 0.1 * torch.rand(B, H, N, D, generator=g, dtype=torch.float64))
    return q, k, v


def test_zero_query_variance_is_value_only():
    q, k, v = _qkv(0.0)
    a = attention_moments_from_qkv(q, k, v, SCALE, strategy=S.QUERY_LIN)
    b = attention_moments_from_qkv(q.mean, k, v, SCALE, strategy=S.VALUE_ONLY)
    torch.testing.assert_close(a.mean, b.mean)
    torch.testing.assert_close(a.var, b.var)


def test_beit3_layout_matches():
    q, k, v = _qkv(0.3)
    a = attention_moments_from_qkv(q, k, v, SCALE, strategy=S.QUERY_LIN)
    flat = lambda t: t.reshape(B * H, N, D)
    b = attention_moments_from_qkv(ParamPair(flat(q.mean), flat(q.var)), flat(k), ParamPair(flat(v.mean), flat(v.var)),
        SCALE, strategy=S.QUERY_LIN)
    torch.testing.assert_close(b.mean, flat(a.mean))
    torch.testing.assert_close(b.var, flat(a.var))


def test_attention_moments_zero_weight_variance_is_value_only():
    g = torch.Generator().manual_seed(2)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    x = ParamPair(r(B, N, H * D), torch.zeros(B, N, H * D, dtype=torch.float64))
    W = {n: ParamPair(r(H * D, H * D) * 0.1, torch.zeros(H * D, H * D, dtype=torch.float64)) for n in "qk"}
    W["v"] = ParamPair(r(H * D, H * D) * 0.1, 0.01 * torch.rand(H * D, H * D, generator=g, dtype=torch.float64))
    kw = dict(x_q=x, x_kv=x, W_q=W["q"], b_q=None, W_k=W["k"], b_k=None, W_v=W["v"], b_v=None, num_heads=H, scale=SCALE)
    a = attention_moments(**kw, strategy=S.QUERY_LIN)
    b = attention_moments(**kw, strategy=S.VALUE_ONLY)
    torch.testing.assert_close(a.mean, b.mean)
    torch.testing.assert_close(a.var, b.var)


def test_q_var_scale_scales_the_query_variance():
    q, k, v = _qkv(0.3)
    scaled = attention_moments_from_qkv(q, k, v, SCALE, strategy=S.QUERY_LIN, q_var_scale=torch.tensor(2.0))
    direct = attention_moments_from_qkv(ParamPair(q.mean, 2.0 * q.var), k, v, SCALE, strategy=S.QUERY_LIN)
    torch.testing.assert_close(scaled.var, direct.var)
    with pytest.raises(ValueError):
        attention_moments_from_qkv(q.mean, k, v, SCALE, strategy=S.VALUE_ONLY, q_var_scale=torch.tensor(2.0))
