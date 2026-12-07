"""Gaussian-predictive metrics for the UCI regression methods (standardised target units unless stated).

Two predictive forms: a single Gaussian N(mu, v_f + sigma^2) (MAP, CVP, Streamlining) and the MC mixture
1/S sum_s N(f_s, sigma^2) (IVON sampling). Every metric is computed in float64.

    nlpd      -mean log p(y)                          (mixture: log-sum-exp over draws)
    rmse      of the predictive mean
    crps      closed form for a Gaussian; exact for the mixture via E|Y - y| - E|Y - Y'| / 2 with
                E|N(a, s^2)| = s (2 phi(a / s) + a / s (2 Phi(a / s) - 1)); the pairwise term uses the first
                CRPS_PAIR_DRAWS draws (unbiased U-statistic excluding s = s')
    cov90     share of y inside the central 90 % interval (mixture: bisection on the mixture CDF)
    kl_f      mean KL(N(mu_t, v_t) || N(mu, v_f)) to the MC moments of f (the calibration target; label-free)
    logvr     mean ln(v_f / v_t)
"""
import math

import torch

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

CRPS_PAIR_DRAWS = 256        # draws in the mixture CRPS pairwise term: 128 / 256 / 1000 (exact, slow)
PAIR_CHUNK      = 128        # examples per chunk of the pairwise term (memory: draws^2 x chunk x 8 B)
Z90             = 1.6448536269514722   # central 90 % interval half-width in sd units
SIGMA_GRID      = (1e-3, 3.0, 241)     # noise-sd search on validation (lo, hi, points; log-spaced, ~3.4 % steps)

# ══════════════════════════════════════════════════════════════════════════════

LOG2PI = math.log(2 * math.pi)


def _abs_mean(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """E|X| for X ~ N(a, s^2), elementwise."""
    z = a / s
    return s * (2 * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) + z * torch.erf(z / math.sqrt(2)))


def gauss_nll(y, mu, v):
    """Per-example -log N(y; mu, v)."""
    return 0.5 * (LOG2PI + torch.log(v) + (y - mu) ** 2 / v)


def kl_gauss(mu_t, v_t, mu, v):
    """Per-example KL(N(mu_t, v_t) || N(mu, v))."""
    return 0.5 * (torch.log(v / v_t) + (v_t + (mu_t - mu) ** 2) / v - 1)


def gaussian_metrics(y, mu, v_f, sigma2, mc_mu=None, mc_v=None) -> dict:
    y, mu, v_f = (t.double() for t in (y, mu, v_f))
    v = v_f + sigma2
    s = v.sqrt()
    out = {
        "nlpd": gauss_nll(y, mu, v).mean().item(),
        "rmse": (y - mu).pow(2).mean().sqrt().item(),
        "crps": (_abs_mean(y - mu, s) - s / math.sqrt(math.pi)).mean().item(),
        "cov90": ((y - mu).abs() <= Z90 * s).double().mean().item(),
        "mean_v_f": v_f.mean().item(),
    }
    if mc_mu is not None:
        mc_mu, mc_v = mc_mu.double(), mc_v.double()
        out["kl_f"] = kl_gauss(mc_mu, mc_v, mu, v_f).mean().item()
        out["logvr"] = torch.log(v_f / mc_v).mean().item()
    return out


def mixture_nlpd(y, draws, sigma2) -> float:
    """-mean log of 1/S sum_s N(y; f_s, sigma2), ``draws`` [S, B]."""
    y, f = y.double(), draws.double()
    logp = torch.logsumexp(-0.5 * (LOG2PI + math.log(sigma2) + (y - f) ** 2 / sigma2), 0) - math.log(f.shape[0])
    return (-logp).mean().item()


def tune_sigma2(y, draws) -> tuple[float, bool]:
    """Protocol 1 (Gal & Ghahramani 2016): the noise variance minimising the validation NLPD of the MC mixture
    ``draws`` [S, B] over the log-spaced SIGMA_GRID; -> (sigma2, whether the pick is a grid edge)."""
    lo, hi, n = SIGMA_GRID
    grid = torch.logspace(math.log10(lo), math.log10(hi), n, dtype=torch.float64)
    nlpd = [mixture_nlpd(y, draws, float(s) ** 2) for s in grid]
    i = min(range(n), key=nlpd.__getitem__)
    return float(grid[i]) ** 2, i in (0, n - 1)


def mixture_metrics(y, draws, sigma2) -> dict:
    """``draws``: [S, B] function draws; predictive 1/S sum_s N(f_s, sigma2)."""
    y, f = y.double(), draws.double()
    S = f.shape[0]
    sig = math.sqrt(sigma2)
    logp = torch.logsumexp(-0.5 * (LOG2PI + math.log(sigma2) + (y - f) ** 2 / sigma2), 0) - math.log(S)
    mu = f.mean(0)
    e_abs = _abs_mean(y - f, torch.full_like(f, sig)).mean(0)
    fp = f[:CRPS_PAIR_DRAWS]
    m = fp.shape[0]
    s2 = torch.full((1,), math.sqrt(2) * sig, dtype=f.dtype)
    diag = m * _abs_mean(torch.zeros(1, dtype=f.dtype), s2)          # the s = s' terms, all equal
    e_pair = torch.cat([(_abs_mean(c[:, None] - c[None], s2).sum((0, 1)) - diag) / (m * (m - 1))
                        for c in fp.split(PAIR_CHUNK, dim=1)])
    lo, hi = _mixture_quantile(f, sig, 0.05), _mixture_quantile(f, sig, 0.95)
    return {
        "nlpd": (-logp).mean().item(),
        "rmse": (y - mu).pow(2).mean().sqrt().item(),
        "crps": (e_abs - 0.5 * e_pair).mean().item(),
        "cov90": ((y >= lo) & (y <= hi)).double().mean().item(),
        "mean_v_f": f.var(0).mean().item(),
    }


def _mixture_quantile(f, sig, q, iters=60):
    """Per-example q-quantile of 1/S sum_s N(f_s, sig^2), by bisection."""
    lo = f.min(0).values - 10 * sig
    hi = f.max(0).values + 10 * sig
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1 + torch.erf((mid - f) / (sig * math.sqrt(2)))).mean(0)
        below = cdf < q
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi)
