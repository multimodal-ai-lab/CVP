"""The Llama CVP maps (norms.rmsnorm_cvp, activations.swiglu_cvp, attention.rope_cvp, twins/llama.py) checked against Monte Carlo.

Exact pieces must match MC to its noise floor (EXACT_TOL, ~3x the relative noise of a variance
estimate at the draw count): RoPE on a diagonal input, the score variance with deterministic K, and
SwiGLU by quadrature (the gate/up pair of a Gaussian input is exactly jointly Gaussian). Approximate
pieces get a stated tolerance: RMSNorm's constant-normaliser rule, and the attention softmax rules,
where "lin" (first order in q, score correlation kept) must beat "delta" (CVP's independent-score rule).

End to end, on a tiny random Llama (2 layers, d = 64, 4 heads, LoRA r = 8 on q/v, fp64):
(a) zero LoRA variance reproduces the HF + LoRA logits for every attention mode;
(b) T = 1 CVP logit variance against MC over the LoRA weights, ratio printed per mode.
"""
import math

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from cvp.models.cvp.activations import swiglu_cvp
from cvp.models.cvp.attention import noisy_query_attention, query_score_moments, rope, rope_cos_sin, rope_cvp
from cvp.models.cvp.norms import rmsnorm_cvp
from cvp.models.cvp.pair import ParamPair
from cvp.models.twins.llama import ATTN_MODES, LlamaCVP

F64 = torch.float64
DRAWS, CHUNK = 400_000, 20_000
EXACT_TOL = 1e-2          # relative error of an MC variance at DRAWS is ~sqrt(2 / DRAWS) ~ 2e-3 per entry


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _mc(fn, mean, var, seed=1):
    """Mean and variance of fn(x) for x ~ N(mean, diag(var)), in float64 chunks."""
    g = _gen(seed)
    s1 = s2 = 0
    for _ in range(DRAWS // CHUNK):
        y = fn(mean + var.sqrt() * torch.randn(CHUNK, *mean.shape, dtype=F64, generator=g))
        s1, s2 = s1 + y.sum(0), s2 + (y ** 2).sum(0)
    m = s1 / DRAWS
    return m, s2 / DRAWS - m ** 2


# ── RMSNorm ───────────────────────────────────────────────────────────────────

def test_rmsnorm_zero_variance_is_hf():
    g = _gen()
    norm = LlamaRMSNorm(256, eps=1e-5)
    norm.weight.data = torch.rand(256, generator=g) + 0.5
    x = torch.randn(3, 5, 256, generator=g)
    for method in ("streamlined", "mvp"):
        assert torch.equal(rmsnorm_cvp(ParamPair(x, torch.zeros_like(x)), norm.weight, 1e-5, method).mean, norm(x))


@pytest.mark.slow
def test_rmsnorm_mvp_tracks_mc():
    """Normaliser treated as a constant: approximate, but D = 256 concentrates it. mvp < streamlined error."""
    g = _gen()
    D = 256
    w = torch.rand(D, generator=g, dtype=F64) + 0.5
    m = torch.randn(4, D, generator=g, dtype=F64)
    v = torch.rand(4, D, generator=g, dtype=F64) * 0.5

    def f(x):
        return w * x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-5)
    mc_m, mc_v = _mc(f, m, v)
    err = {k: _rel(rmsnorm_cvp(ParamPair(m, v), w, 1e-5, k).var, mc_v) for k in ("streamlined", "mvp")}
    print(f"\nRMSNorm var rel err vs MC: {err}")
    assert err["mvp"] < 2e-2 and err["mvp"] < err["streamlined"]
    assert _rel(rmsnorm_cvp(ParamPair(m, v), w, 1e-5, "mvp").mean, mc_m) < 1e-2


# ── SwiGLU ────────────────────────────────────────────────────────────────────

def _swiglu_setup(input_var):
    g = _gen(2)
    D, H = 16, 24
    wg = torch.randn(H, D, generator=g, dtype=F64) * 0.5
    wu = torch.randn(H, D, generator=g, dtype=F64) * 0.5
    m = torch.randn(3, D, generator=g, dtype=F64)
    v = torch.rand(3, D, generator=g, dtype=F64) * input_var
    return wg, wu, m, v


def test_swiglu_zero_variance_is_exact():
    wg, wu, m, _ = _swiglu_setup(0.0)
    ref = nn.functional.silu(m @ wg.T) * (m @ wu.T)
    for method in ("delta", "quadrature"):
        out = swiglu_cvp(ParamPair(m, torch.zeros_like(m)), wg, wu, method)
        assert torch.allclose(out.mean, ref, rtol=1e-12, atol=1e-12) and out.var.abs().max() < 1e-12


@pytest.mark.parametrize("input_var", [0.05, 0.5])
def test_swiglu_quadrature_exact_vs_mc(input_var):
    wg, wu, m, v = _swiglu_setup(input_var)
    mc_m, mc_v = _mc(lambda x: nn.functional.silu(x @ wg.T) * (x @ wu.T), m, v)
    quad = swiglu_cvp(ParamPair(m, v), wg, wu, "quadrature")
    delta = swiglu_cvp(ParamPair(m, v), wg, wu, "delta")
    print(f"\nSwiGLU v={input_var}: quadrature var err {_rel(quad.var, mc_v):.2e}, delta {_rel(delta.var, mc_v):.2e}")
    assert _rel(quad.var, mc_v) < EXACT_TOL and _rel(quad.mean, mc_m) < EXACT_TOL
    assert _rel(quad.var, mc_v) < _rel(delta.var, mc_v)


# ── RoPE, scores, attention ───────────────────────────────────────────────────

B, H, S, D_HEAD = 2, 2, 6, 8


def _cos_sin():
    inv_freq = 1.0 / (10000 ** (torch.arange(0, D_HEAD, 2).float() / D_HEAD))
    return rope_cos_sin(torch.arange(S).expand(B, S), inv_freq, F64)


def _qkv(q_var, v_var, seed=3):
    g = _gen(seed)
    q = torch.randn(B, H, S, D_HEAD, generator=g, dtype=F64)
    k = torch.randn(B, H, S, D_HEAD, generator=g, dtype=F64)
    v = torch.randn(B, H, S, D_HEAD, generator=g, dtype=F64)
    qv = torch.rand(B, H, S, D_HEAD, generator=g, dtype=F64) * q_var
    vv = torch.rand(B, H, S, D_HEAD, generator=g, dtype=F64) * v_var
    return q, qv, k, v, vv


def test_rope_exact_marginals():
    cos, sin = _cos_sin()
    q, qv, *_ = _qkv(0.3, 0.0)
    mc_m, mc_v = _mc(lambda x: rope(x, cos, sin), q, qv)
    out = rope_cvp(ParamPair(q, qv), cos, sin)
    assert _rel(out.mean, mc_m) < EXACT_TOL and _rel(out.var, mc_v) < EXACT_TOL


@pytest.mark.slow
def test_score_moments_exact():
    q, qv, k, *_ = _qkv(0.3, 0.0)
    scale = D_HEAD ** -0.5
    mc_m, mc_v = _mc(lambda x: x @ k.transpose(-2, -1) * scale, q, qv)
    mu, var = query_score_moments(ParamPair(q, qv), k, scale)
    assert _rel(mu, mc_m) < EXACT_TOL and _rel(var, mc_v) < EXACT_TOL


def _causal_mask():
    allowed = torch.ones(S, S, dtype=torch.bool).tril()
    return torch.zeros(1, 1, S, S, dtype=F64).masked_fill(~allowed, torch.finfo(F64).min)


def _mc_attention(q, qv, k, v, vv, mask, scale, seed=4):
    """Sample q and v jointly (independent), push through softmax(q k^T s + mask) @ v."""
    g = _gen(seed)
    s1 = s2 = 0
    for _ in range(DRAWS // CHUNK):
        qs = q + qv.sqrt() * torch.randn(CHUNK, *q.shape, dtype=F64, generator=g)
        vs = v + vv.sqrt() * torch.randn(CHUNK, *v.shape, dtype=F64, generator=g)
        y = torch.softmax(qs @ k.transpose(-2, -1) * scale + mask, -1) @ vs
        s1, s2 = s1 + y.sum(0), s2 + (y ** 2).sum(0)
    m = s1 / DRAWS
    return m, s2 / DRAWS - m ** 2


@pytest.mark.slow
@pytest.mark.parametrize("q_var,v_var", [(0.3, 0.05)])
def test_noisy_query_attention_vs_mc(q_var, v_var):
    """Approximate (first order in the score noise): "lin" within 25 % at q_var 0.3, and it
    must beat CVP's independent-score "delta" rule, which misses the shift invariance of a row."""
    q, qv, k, v, vv = _qkv(q_var, v_var)
    scale, mask = D_HEAD ** -0.5, _causal_mask()
    mc_m, mc_v = _mc_attention(q, qv, k, v, vv, mask, scale)
    err = {}
    for rule in ("delta", "lin"):
        out = noisy_query_attention(ParamPair(q, qv), k, ParamPair(v, vv), scale, mask, rule, head_chunk=1)
        err[rule] = (_rel(out.mean, mc_m), _rel(out.var, mc_v))
    print(f"\nattention q_var={q_var} v_var={v_var}: (mean err, var err) {err}")
    assert err["lin"][1] < 0.25
    assert err["lin"][1] < err["delta"][1]


# ── end to end: tiny Llama + LoRA ─────────────────────────────────────────────

R, SCALING, VOCAB = 8, 2.0, 50


class _LoRA(nn.Module):
    """PEFT-equivalent LoRA on a Linear, with M weight draws: input batch = M blocks of the same prompts."""

    def __init__(self, base, A, B):
        super().__init__()
        self.base_layer, self.A, self.B = base, A, B          # A [M, r, in], B [M, out, r]

    def forward(self, x):
        M = self.A.shape[0]
        xb = x.reshape(M, -1, x.shape[-1])
        lo = (xb @ self.A.transpose(1, 2)) @ self.B.transpose(1, 2)
        return self.base_layer(x) + SCALING * lo.reshape(*x.shape[:-1], -1)


def _tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64, rms_norm_eps=1e-5,
        initializer_range=0.15, attn_implementation="sdpa")
    model = LlamaForCausalLM(cfg).to(F64).eval()
    g = _gen(5)
    post = []
    for layer in model.model.layers:
        d = {}
        for name in ("q", "v"):
            base = getattr(layer.self_attn, f"{name}_proj")
            A_m = torch.randn(R, base.in_features, generator=g, dtype=F64) * 0.1
            B_m = torch.randn(base.out_features, R, generator=g, dtype=F64) * 0.1
            A_v = torch.rand(R, base.in_features, generator=g, dtype=F64) * 4e-3
            B_v = torch.rand(base.out_features, R, generator=g, dtype=F64) * 4e-3
            d[name] = (A_m, B_m, A_v, B_v)
            setattr(layer.self_attn, f"{name}_proj", _LoRA(base, A_m[None], B_m[None]))
        post.append(d)
    ids = torch.randint(1, VOCAB, (3, 10), generator=g)
    am = torch.ones_like(ids)
    am[1, :3] = 0                                  # left padding, as ivon-lora's collator
    am[2, :6] = 0
    ids = ids.masked_fill(am == 0, 1)              # pad token = bos = 1
    return model, post, ids, am


def _twin(model, post, mode, zero_var=False):
    lora = [{k: (A, Bm, A_v * (0 if zero_var else 1), B_v * (0 if zero_var else 1))
        for k, (A, Bm, A_v, B_v) in d.items()} for d in post]
    return LlamaCVP(model.model, model.lm_head.weight, lora, SCALING, model.model.rotary_emb.inv_freq, attn_mode=mode)


def _set_draws(model, post, draws):
    for layer, d, dr in zip(model.model.layers, post, draws):
        for name in ("q", "v"):
            mod = getattr(layer.self_attn, f"{name}_proj")
            mod.A, mod.B = dr[name]


@torch.no_grad()
def test_tiny_llama_zero_variance_reproduces_hf():
    model, post, ids, am = _tiny()
    ref = model(input_ids=ids, attention_mask=am).logits[:, -1]
    for mode in ATTN_MODES:
        out = _twin(model, post, mode, zero_var=True)(ids, am)
        diff = float((out.mean - ref).abs().max())
        print(f"\nzero-variance {mode}: max |logit diff| = {diff:.2e}, max var = {float(out.var.max()):.1e}")
        assert diff < 1e-10 and float(out.var.max()) < 1e-20     # quadrature's centred pass leaves ~eps^2


@pytest.mark.slow
@torch.no_grad()
def test_tiny_llama_variance_vs_mc():
    """T = 1 logit variance vs MC over the LoRA posterior (M = 40k draws), per attention mode.

    v_only ignores the q-LoRA variance, so it should UNDER-estimate; the q_var modes add it. Reported, with
    a loose band (0.5, 2) on the geometric-mean ratio; the numbers are the result, not the assertion.
    """
    model, post, ids, am = _tiny()
    M, chunk = 40_000, 2_000
    g = _gen(6)
    s1 = s2 = 0
    for _ in range(M // chunk):
        draws = [{k: (A + A_v.sqrt() * torch.randn(chunk, *A.shape, dtype=F64, generator=g),
            Bm + B_v.sqrt() * torch.randn(chunk, *Bm.shape, dtype=F64, generator=g))
            for k, (A, Bm, A_v, B_v) in d.items()} for d in post]
        _set_draws(model, post, draws)
        y = model(input_ids=ids.repeat(chunk, 1), attention_mask=am.repeat(chunk, 1)).logits[:, -1]
        y = y.view(chunk, *ids.shape[:1], VOCAB)
        s1, s2 = s1 + y.sum(0), s2 + (y ** 2).sum(0)
    _set_draws(model, post, [{k: (A[None], Bm[None]) for k, (A, Bm, _, _) in d.items()} for d in post])
    mc_m = s1 / M
    mc_v = s2 / M - mc_m ** 2
    res = {}
    for mode in ATTN_MODES:
        out = _twin(model, post, mode)(ids, am)
        ratio = out.var / mc_v
        res[mode] = (float(ratio.log().mean().exp()), float(ratio.median()), _rel(out.mean, mc_m))
    print(f"\nlogit var ratio CVP / MC (geomean, median, mean rel err): {res}; "
        f"MC logit std median {float(mc_v.sqrt().median()):.3f}")
    for mode, (gm, _, _) in res.items():
        assert 0.5 < gm < 2.0, mode
    assert res["v_only"][0] < res["q_var_lin"][0]
    assert not math.isnan(sum(r[0] for r in res.values()))
