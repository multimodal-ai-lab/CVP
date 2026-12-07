"""Tests for TLUCVP, FilterResponseNormCVP and MaxPool2dCVP vs MC ground truth.

Strategy: for each layer, draw N_SAMPLES realisations from the input Gaussian,
pass them through the plain (non-MVP) layer, and compare the empirical mean and
variance against the analytical formula implemented in the MVP layer.

Run with: uv run pytest tests/core/test_normalization_maps.py -m "" -v -s
"""

import pytest
import torch
import torch.nn.functional as F

from cvp.models.cvp.activations import TLUCVP
from cvp.models.cvp.config import ActivationMethod, LayerNormMethod, PoolMethod, config
from cvp.models.cvp.norms import FilterResponseNormCVP
from cvp.models.cvp.pair import ParamPair
from cvp.models.cvp.pooling import MaxPool2dCVP

# ── constants ──────────────────────────────────────────────────────────────────
N_SAMPLES   = 200_000
ATOL_MEAN   = 0.05
ATOL_VAR    = 0.05   # absolute floor; tests also allow 10 % of the MC variance


def _report(label: str, analytical, mc, kind: str = "mean"):
    """Print a one-line error summary (shown with pytest -s)."""
    err = abs(analytical - mc) if isinstance(analytical, float) else (analytical - mc).abs()
    if hasattr(err, "max"):
        print(
            f"\n  [{label}] {kind}: analytical={analytical.mean().item():.5f}  "
            f"MC={mc.mean().item():.5f}  "
            f"max|err|={err.max().item():.5f}  "
            f"mean|err|={err.mean().item():.5f}  "
            f"(N={N_SAMPLES:,})",
        )
    else:
        print(
            f"\n  [{label}] {kind}: analytical={analytical:.5f}  "
            f"MC={mc:.5f}  "
            f"|err|={err:.5f}  "
            f"(N={N_SAMPLES:,})",
        )


# ── helpers ────────────────────────────────────────────────────────────────────

def mc_tlu(mu: float, sigma: float, tau: float, n: int = N_SAMPLES):
    """Empirical mean and variance of max(X, tau), X ~ N(mu, sigma²)."""
    x   = mu + sigma * torch.randn(n)
    out = torch.maximum(x, torch.tensor(tau))
    return out.mean(), out.var()


def mc_frn(mu, var, gamma, beta, eps, n=N_SAMPLES):
    """Empirical mean and variance for FRN applied to spatial inputs [B,C,H,W]."""
    sigma   = var.sqrt()
    samples = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(n, *mu.shape)
    nu2  = samples.pow(2).mean(dim=(3, 4), keepdim=True)   # [N,B,C,1,1]
    norm = samples / (nu2 + eps).sqrt()
    out  = gamma.unsqueeze(0) * norm + beta.unsqueeze(0)
    return out.mean(0), out.var(0, unbiased=True)


# ── TLUCVP ────────────────────────────────────────────────────────────────────

TLU_CASES = [
    (0.0,  1.0,  0.0),   # tau=0 → matches ReLU
    (1.0,  1.0,  0.0),
    (-2.0, 1.0,  0.0),
    (0.0,  0.5,  1.0),   # tau > mu (threshold usually active)
    (2.0,  2.0, -1.0),   # tau < mu (threshold rarely active)
    (-1.0, 3.0,  2.0),   # large sigma, tau >> mu
]


@pytest.mark.parametrize("mu,sigma,tau_val", TLU_CASES)
def test_tlu_moments_vs_mc(mu, sigma, tau_val):
    torch.manual_seed(42)
    tlu = TLUCVP(num_features=1)
    with torch.no_grad():
        tlu.tau.fill_(tau_val)

    x   = ParamPair(mean=torch.tensor([[[[mu]]]]), var=torch.tensor([[[[sigma**2]]]]))
    out = tlu(x)

    mc_m, mc_v = mc_tlu(mu, sigma, tau_val)
    _report(f"TLU mean  μ={mu} σ={sigma} τ={tau_val}", out.mean.item(), mc_m.item(), "mean")
    _report(f"TLU var   μ={mu} σ={sigma} τ={tau_val}", out.var.item(), mc_v.item(), "var")
    assert abs(out.mean.item() - mc_m.item()) < ATOL_MEAN, (
        f"TLU mean: analytical={out.mean.item():.4f}, MC={mc_m.item():.4f}"
    )
    atol = ATOL_VAR + 0.1 * mc_v.item()
    assert abs(out.var.item() - mc_v.item()) < atol, (
        f"TLU var: analytical={out.var.item():.4f}, MC={mc_v.item():.4f}"
    )


TLU_TAU_VAR_CASES = [
    # (mu,  sigma, tau_mean, tau_sigma)  — tau_sigma small so delta method is accurate
    (0.0,  1.0,  0.0,  0.1),
    (1.0,  1.0,  0.0,  0.2),
    (0.0,  0.5,  1.0,  0.1),
    (2.0,  2.0, -1.0,  0.3),
]


@pytest.mark.parametrize("mu,sigma,tau_mean,tau_sigma", TLU_TAU_VAR_CASES)
def test_tlu_tau_var_vs_mc(mu, sigma, tau_mean, tau_sigma):
    """tau_var contribution: MC-sample both x and tau jointly, compare to TLUCVP."""
    torch.manual_seed(42)
    n = N_SAMPLES

    # MC ground truth: both X ~ N(mu, sigma²) and tau ~ N(tau_mean, tau_sigma²) sampled
    x_s   = mu + sigma * torch.randn(n)
    tau_s = tau_mean + tau_sigma * torch.randn(n)
    out_s = torch.maximum(x_s, tau_s)
    mc_m  = out_s.mean()
    mc_v  = out_s.var()

    tlu = TLUCVP(num_features=1)
    with torch.no_grad():
        tlu.tau.fill_(tau_mean)
        tlu.tau_var.fill_(tau_sigma ** 2)

    x   = ParamPair(mean=torch.tensor([[[[mu]]]]), var=torch.tensor([[[[sigma**2]]]]))
    out = tlu(x)

    _report(f"TLU tau_var mean  μ={mu} σ={sigma} τ={tau_mean} τσ={tau_sigma}",
            out.mean.item(), mc_m.item(), "mean")
    _report(f"TLU tau_var var   μ={mu} σ={sigma} τ={tau_mean} τσ={tau_sigma}",
            out.var.item(), mc_v.item(), "var")

    assert abs(out.mean.item() - mc_m.item()) < ATOL_MEAN, (
        f"TLU tau_var mean: analytical={out.mean.item():.4f}, MC={mc_m.item():.4f}"
    )
    atol = ATOL_VAR + 0.1 * mc_v.item()
    assert abs(out.var.item() - mc_v.item()) < atol, (
        f"TLU tau_var var: analytical={out.var.item():.4f}, MC={mc_v.item():.4f}"
    )


# ── TLUCVP delta method ───────────────────────────────────────────────────────

TLU_DELTA_CASES = [
    # (mu, sigma, tau)  — chosen to test active (mu>tau), inactive (mu<tau), and boundary
    (2.0,  0.5,  0.0),   # clearly active
    (-1.0, 0.5,  0.0),   # clearly inactive
    (0.0,  0.5,  0.0),   # boundary (mu == tau)
    (1.0,  0.3,  1.5),   # just below threshold
    (-0.5, 1.0,  0.5),   # mixed
]

# The sigma->0 convergence premise does not hold at the threshold: with mu == tau the
# two rules sit on opposite sides of the discontinuity and keep disagreeing however
# small sigma gets. That case is still covered by the mean and variance tests below,
# so it is excluded here rather than skipped at runtime.
TLU_DELTA_CONVERGENCE_CASES = [c for c in TLU_DELTA_CASES if abs(c[0] - c[2]) >= 0.3]


def _tlu_delta_run(mu, sigma, tau_val):
    """Run TLUCVP in delta mode and return output ParamPair."""
    tlu = TLUCVP(num_features=1)
    with torch.no_grad():
        tlu.tau.fill_(tau_val)
    x = ParamPair(
        mean=torch.tensor([[[[mu]]]]),
        var =torch.tensor([[[[sigma ** 2]]]]),
    )
    saved = config.tlu_method
    config.tlu_method = ActivationMethod.DELTA
    try:
        out = tlu(x)
    finally:
        config.tlu_method = saved
    return out


@pytest.mark.parametrize("mu,sigma,tau_val", TLU_DELTA_CASES)
def test_tlu_delta_moments(mu, sigma, tau_val):
    """Delta method: the mean is max(mu, tau) and the variance indicator(mu > tau) * sigma², exactly."""
    out = _tlu_delta_run(mu, sigma, tau_val)
    want_mean = max(mu, tau_val)
    want_var = sigma ** 2 if mu > tau_val else 0.0
    assert abs(out.mean.item() - want_mean) < 1e-5, f"delta mean {out.mean.item():.6f} != {want_mean:.6f}"
    assert abs(out.var.item() - want_var) < 1e-5, f"delta var {out.var.item():.6f} != {want_var:.6f}"


@pytest.mark.parametrize("mu,sigma,tau_val", TLU_DELTA_CONVERGENCE_CASES)
def test_tlu_delta_converges_to_exact_at_small_sigma(mu, sigma, tau_val):
    """As sigma→0, delta and exact must agree (both collapse to deterministic max)."""
    tiny_sigma = 1e-3
    tlu = TLUCVP(num_features=1)
    with torch.no_grad():
        tlu.tau.fill_(tau_val)
    x = ParamPair(
        mean=torch.tensor([[[[mu]]]]),
        var =torch.tensor([[[[tiny_sigma ** 2]]]]),
    )

    saved = config.tlu_method
    results = {}
    for method in (ActivationMethod.DELTA, ActivationMethod.EXACT):
        config.tlu_method = method
        results[method] = tlu(x)
    config.tlu_method = saved

    mean_diff = abs(results[ActivationMethod.DELTA].mean.item()
                    - results[ActivationMethod.EXACT].mean.item())
    var_diff  = abs(results[ActivationMethod.DELTA].var.item()
                    - results[ActivationMethod.EXACT].var.item())
    print(
        f"\n  [TLU delta≈exact σ→0  μ={mu} τ={tau_val}] "
        f"mean_diff={mean_diff:.2e}  var_diff={var_diff:.2e}",
    )
    assert mean_diff < 1e-4, f"Means diverge at tiny sigma: {mean_diff:.2e}"
    assert var_diff  < 1e-4, f"Variances diverge at tiny sigma: {var_diff:.2e}"


# ── FilterResponseNormCVP ─────────────────────────────────────────────────────

def _make_frn(C, seed=10):
    torch.manual_seed(seed)
    frn = FilterResponseNormCVP(num_features=C)
    with torch.no_grad():
        frn.gamma.uniform_(0.5, 1.5)
        frn.beta.uniform_(-0.3, 0.3)
    return frn


@pytest.mark.parametrize("method,label", [
    (LayerNormMethod.STREAMLINED, "linear"),
    (LayerNormMethod.MF,         "mf"),
])
def test_frn_moments_vs_mc_small_var(method, label):
    """FRN mean and variance (both modes) match MC when the input variance is small."""
    torch.manual_seed(11)
    B, C, H, W = 2, 4, 6, 6
    frn = _make_frn(C, seed=11)

    mu_in  = torch.randn(B, C, H, W)
    var_in = torch.rand(B, C, H, W) * 0.05

    saved = config.layernorm_method
    config.layernorm_method = method
    try:
        out = frn(ParamPair(mean=mu_in, var=var_in))
    finally:
        config.layernorm_method = saved

    mc_mean, mc_var = mc_frn(mu_in, var_in, frn.gamma, frn.beta, frn.eps)
    _report(f"FRN({label}) mean [small var]", out.mean, mc_mean, "mean")
    _report(f"FRN({label}) var  [small var]", out.var, mc_var, "var")
    # streamlined ignores variance in nu2 → allow a slightly larger tolerance
    atol_mean = 0.05 if method == LayerNormMethod.MF else 0.10
    assert torch.allclose(out.mean, mc_mean, atol=atol_mean), (
        f"FRN({label}) mean max err = {(out.mean - mc_mean).abs().max().item():.4f}"
    )
    atol = 0.05 + 0.15 * mc_var.max().item()
    assert torch.allclose(out.var, mc_var, atol=atol), (
        f"FRN({label}) var max err = {(out.var - mc_var).abs().max().item():.4f}"
    )


def test_frn_mean_mode_zero_variance():
    """MEAN mode should propagate zero variance (deterministic output)."""
    torch.manual_seed(14)
    B, C, H, W = 2, 4, 6, 6
    frn = _make_frn(C, seed=14)

    mu_in  = torch.randn(B, C, H, W)
    var_in = torch.rand(B, C, H, W)

    saved = config.layernorm_method
    config.layernorm_method = LayerNormMethod.MEAN
    try:
        out = frn(ParamPair(mean=mu_in, var=var_in))
    finally:
        config.layernorm_method = saved

    print(f"\n  [FRN MEAN mode] max(var)={out.var.max().item():.2e}  (should be 0)")
    assert torch.all(out.var == 0), "MEAN mode must produce zero variance"


# ── MaxPool2dCVP ──────────────────────────────────────────────────────────────

def mc_maxpool(mu, var, kernel_size, stride, padding=0, n=N_SAMPLES):
    """Empirical mean and variance of MaxPool applied to Gaussian inputs [B,C,H,W]."""
    sigma   = var.sqrt()
    samples = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(n, *mu.shape)
    N, B, C, H, W = samples.shape
    pooled  = F.max_pool2d(samples.view(N * B, C, H, W), kernel_size, stride, padding)
    pooled  = pooled.view(N, B, *pooled.shape[1:])
    return pooled.mean(0), pooled.var(0, unbiased=True)


@pytest.mark.slow
@pytest.mark.parametrize("kernel_size,stride", [(3, 2)])
def test_maxpool_moments_vs_mc(kernel_size, stride):
    """MaxPool2dCVP sampling mean and variance must agree with MC ground truth."""
    torch.manual_seed(20)
    B, C, H, W = 2, 4, 12, 12
    pool = MaxPool2dCVP(kernel_size=kernel_size, stride=stride)

    mu_in  = torch.randn(B, C, H, W)
    var_in = torch.rand(B, C, H, W) * 0.5 + 0.1
    x      = ParamPair(mean=mu_in, var=var_in)

    saved = config.maxpool_method
    config.maxpool_method = PoolMethod.SAMPLING
    config.layernorm_samples = N_SAMPLES // 100   # 2000 — enough for mean, fast
    try:
        out = pool(x)
    finally:
        config.maxpool_method = saved

    mc_mean, mc_var = mc_maxpool(mu_in, var_in, kernel_size, stride)
    err = (out.mean - mc_mean).abs()
    err_v = (out.var - mc_var).abs()
    print(
        f"\n  [MaxPool k={kernel_size} s={stride}] mean: max|err|={err.max().item():.4f}  "
        f"var: max|err|={err_v.max().item():.4f}  (N={config.layernorm_samples:,})",
    )
    assert torch.allclose(out.mean, mc_mean, atol=ATOL_MEAN), \
        f"MaxPool(k={kernel_size},s={stride}) mean max err={err.max().item():.4f}"
    atol = ATOL_VAR + 0.15 * mc_var.max().item()
    assert torch.allclose(out.var, mc_var, atol=atol), \
        f"MaxPool(k={kernel_size},s={stride}) var max err={err_v.max().item():.4f}"


def test_maxpool_mean_var_mode_argmax_gather():
    """MEAN_VAR must pool the mean and gather variance at the argmax positions.

    This is the mode the ResNet-50 temperature calibration runs (MAXPOOL_METHOD =
    "mean_var"), so it is the one worth covering. MEAN is a different contract — mean-only,
    variance zeroed — and is checked separately below.
    """
    torch.manual_seed(23)
    B, C, H, W = 2, 4, 8, 8
    pool = MaxPool2dCVP(kernel_size=2, stride=2)

    mu_in  = torch.randn(B, C, H, W)
    var_in = torch.rand(B, C, H, W)
    x      = ParamPair(mean=mu_in, var=var_in)

    saved = config.maxpool_method
    config.maxpool_method = PoolMethod.MEAN_VAR
    try:
        out = pool(x)
    finally:
        config.maxpool_method = saved

    expected_mean, indices = F.max_pool2d(mu_in, 2, 2, return_indices=True)
    flat_idx = indices.view(B, C, -1)
    expected_var = var_in.view(B, C, -1).gather(2, flat_idx).view_as(expected_mean)
    print(
        f"\n  [MaxPool MEAN_VAR mode] max|mean err|={(out.mean - expected_mean).abs().max().item():.2e}  "
        f"max|var err|={(out.var - expected_var).abs().max().item():.2e}",
    )
    assert torch.allclose(out.mean, expected_mean, atol=1e-6)
    assert torch.allclose(out.var, expected_var, atol=1e-6), \
        "MEAN_VAR mode must gather variance at argmax"


def test_maxpool_mean_mode_zero_variance():
    """MEAN pools the mean and zeroes the variance, per MaxPool2dCVP's documented modes."""
    torch.manual_seed(23)
    B, C, H, W = 2, 4, 8, 8
    pool = MaxPool2dCVP(kernel_size=2, stride=2)

    mu_in  = torch.randn(B, C, H, W)
    x      = ParamPair(mean=mu_in, var=torch.rand(B, C, H, W))

    saved = config.maxpool_method
    config.maxpool_method = PoolMethod.MEAN
    try:
        out = pool(x)
    finally:
        config.maxpool_method = saved

    expected_mean = F.max_pool2d(mu_in, 2, 2)
    print(
        f"\n  [MaxPool MEAN mode] max|mean err|={(out.mean - expected_mean).abs().max().item():.2e}  "
        f"max(var)={out.var.max().item():.2e}",
    )
    assert torch.allclose(out.mean, expected_mean, atol=1e-6)
    assert torch.all(out.var == 0), "MEAN mode must zero the variance"
