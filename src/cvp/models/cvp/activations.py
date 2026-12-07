"""The activation moment maps: per activation function its exact moments, its delta map, the layer that applies them.

- `ACTIVATIONS` maps an activation module's type to its `ActivationMaps`; `ActivationFunctionCVP` wraps any
    activation module and applies the map of maps.activation_method. A type without an entry gets the Delta method
    by autograd.
- Sections: piecewise linear (ReLU, Heaviside, TLU), smooth (GELU, tanh), gated (SwiGLU).

    act = ActivationFunctionCVP(nn.GELU())      # out = act(ParamPair(mean, var))
"""
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.compiled import activation_moments, moment_op_applies, prewarm, tlu_moments
from cvp.models.cvp.config import ActivationMethod, MapMixin, config
from cvp.models.cvp.generic import _gh, delta_moments, module_fn, random_params
from cvp.models.cvp.pair import ParamPair, chunked_over_batch

logger = logging.getLogger(__name__)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _phi(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) * _INV_SQRT_2PI


# ── piecewise linear ──────────────────────────────────────────────────────────────────────────────────────────────

def relu_moments(m: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = m / torch.sqrt(v)

    m_out = m * torch.special.ndtr(alpha) + torch.sqrt(v) * _phi(alpha)
    v_out = v * torch.special.ndtr(alpha) + m_out * (m - m_out)

    return m_out, torch.clamp(v_out, min=0)


def relu_delta(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (m > 0).float() * v


class Heaviside(nn.Module):
    """The step function: 1 for x > 0, else 0."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x > 0).to(x.dtype)


def heaviside_moments(m: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m_out = torch.special.ndtr(m / torch.sqrt(v))   # P(x > 0); the output is Bernoulli
    v_out = m_out * (1.0 - m_out)

    return m_out, v_out


def heaviside_delta(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(v)


class TLUCVP(MapMixin, nn.Module):
    """Thresholded Linear Unit (TLU) with exact variance propagation.

    TLU: y = max(x, tau),  tau is a learnable per-channel threshold.

    Under X ~ N(mu, sigma²), with alpha = (mu - tau) / sigma:
        E[max(X, tau)]   = mu * Phi(alpha) + sigma * phi(alpha) + tau * Phi(-alpha)
        E[max(X, tau)²]  = (mu² + sigma²) * Phi(alpha) + (mu + tau) * sigma * phi(alpha)
        Var[max(X, tau)] = E[max(X,tau)²] - E[max(X,tau)]²

    tau uncertainty: if tau_var > 0 (IVON posterior variance for tau), the law of
    total variance adds a delta-method correction to the output variance:
        Var_tau[E_X[max(X,tau)]] ≈ Phi(-alpha)² * tau_var
    because d/dtau E_X[max(X,tau)] = P(X < tau) = Phi(-alpha).
    tau_var defaults to zero (tau treated as deterministic).
    """
    MAP_KIND = "act"

    def __init__(self, num_features: int):
        super().__init__()
        self.tau     = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.tau_var = nn.Parameter(torch.zeros(1, num_features, 1, 1),
                                    requires_grad=False)

    @classmethod
    def from_tlu(cls, tlu: nn.Module) -> "TLUCVP":
        obj = cls(num_features=tlu.tau.shape[1])
        with torch.no_grad():
            obj.tau.copy_(tlu.tau)
        return obj

    @staticmethod
    def _phi(alpha: torch.Tensor) -> torch.Tensor:
        return _INV_SQRT_2PI * torch.exp(-0.5 * alpha ** 2)

    def forward(self, x: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(torch.max(x.mean, self.tau))
        return chunked_over_batch(self._moments, x, config.activation_chunk)

    def _moments(self, x: ParamPair) -> ParamPair:
        if self.maps is config and moment_op_applies("tlu", x.mean, x.var):   # the op reads the global map
            return ParamPair(*tlu_moments(x.mean, x.var, self.tau, self.tau_var))
        return ParamPair(*self._moments_math(x.mean, x.var))

    def _moments_math(self, m: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The TLU map of maps.tlu_method on (m, v): (mean, var)."""
        if self.maps.tlu_method == ActivationMethod.DELTA:
            # Delta method: propagate variance only through the active region.
            # f(x) = max(x, τ)  →  f'(x) = 𝟙[x > τ]
            # E[f(X)] ≈ max(μ, τ),  Var[f(X)] ≈ 𝟙[μ > τ] · σ²
            indicator = (m > self.tau).float()
            m_out = torch.max(m, self.tau)
            v_out = indicator * v
            # tau_var correction: d/dτ max(μ,τ) = 𝟙[μ ≤ τ] = 1 - indicator
            v_out = v_out + (1.0 - indicator) ** 2 * self.tau_var
            return m_out, v_out

        if self.maps.tlu_method == ActivationMethod.SHIFT:
            # Shift approach: y = τ + ReLU(z),  z = x − τ ~ N(μ−τ, σ²_x + σ²_τ).
            # Applies exact ReLU Gaussian integral to z, then adds τ back.
            # σ²_y = σ²_τ + σ²_w  (ignores Cov[τ, ReLU(z)], valid when σ²_τ is small).
            mu_z   = m - self.tau
            sig2_z = (v + self.tau_var).clamp(min=1e-12)
            sig_z  = sig2_z.sqrt()
            alpha  = mu_z / sig_z

            Phi_a = torch.special.ndtr(alpha)
            phi_a = self._phi(alpha)

            mu_w  = mu_z * Phi_a + sig_z * phi_a
            e_w2  = (mu_z ** 2 + sig2_z) * Phi_a + mu_z * sig_z * phi_a
            var_w = (e_w2 - mu_w ** 2).clamp(min=0)

            return self.tau + mu_w, self.tau_var + var_w

        sigma = v.clamp(min=1e-12).sqrt()
        alpha = (m - self.tau) / sigma

        Phi_a  = torch.special.ndtr(alpha)
        Phi_na = 1.0 - Phi_a
        phi_a  = self._phi(alpha)

        m_out = m * Phi_a + sigma * phi_a + self.tau * Phi_na
        # E[max(X,τ)²] = E[X²; X>τ] + τ²·P(X≤τ)
        #              = (μ²+σ²)Φ(α) + (μ+τ)σφ(α) + τ²Φ(-α)
        e_x2  = (m ** 2 + v) * Phi_a + (m + self.tau) * sigma * phi_a + self.tau ** 2 * Phi_na
        v_out = (e_x2 - m_out ** 2).clamp(min=0)

        # Delta-method correction from tau's posterior variance (zero by default)
        v_out = v_out + Phi_na ** 2 * self.tau_var

        return m_out, v_out


# ── smooth ────────────────────────────────────────────────────────────────────────────────────────────────────────

# 3-point Gauss-Legendre nodes / weights on [0, 1] for the bivariate normal CDF (Owen's T) of the exact GELU, and the
# probabilists' Gauss-Hermite nodes / weights (normalised to sum 1) of the tanh moments. Plain Python floats, used as
# scalars: no tensor that a state_dict, a meta-device construction or a CUDA graph could clobber; under torch.compile
# they fold into the kernels.
_gl_t, _gl_w = np.polynomial.legendre.leggauss(3)
GL_NODES = tuple((float(t), float(w)) for t, w in zip((_gl_t + 1) / 2, _gl_w / 2))
TANH_GH_NODES = 128   # Gauss-Hermite nodes of the tanh moments (see tanh_moments)
_gh_z, _gh_w = np.polynomial.hermite_e.hermegauss(TANH_GH_NODES)
TANH_GH = (tuple(float(z) for z in _gh_z), tuple(float(w) for w in _gh_w / _gh_w.sum()))


def _bvn_corr(h_sq: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Owen's T integral: (1/pi) * integral_a^1 exp(-h^2*(1+t^2)/2) / (1+t^2) dt
    where a = sqrt((1-rho)/(1+rho)).  Returns the correction term only (not Phi(h)^2).
    """
    rho       = torch.clamp(rho, 0.0, 1.0)
    a         = torch.sqrt((1.0 - rho) / (1.0 + rho))
    one_min_a = 1.0 - a
    integral  = None
    for t_k, w_k in GL_NODES:                       # 3 scalar nodes: t = a + (1 - a) t_k
        t    = a + one_min_a * t_k
        t_sq = t * t
        term = w_k * torch.exp(-h_sq * (1.0 + t_sq) * 0.5) / (1.0 + t_sq)
        integral = term if integral is None else integral + term
    return one_min_a * integral / math.pi


def gelu_moments(m: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    one_plus_v  = 1.0 + v
    s           = torch.rsqrt(one_plus_v)
    s_sq        = s * s
    mu_t        = m * s
    rho_p       = v * s_sq
    one_plus_2v = 1.0 + 2.0 * v
    alpha       = mu_t * torch.rsqrt(one_plus_2v)

    phi_mt  = _phi(mu_t)
    Phi_mt  = torch.special.ndtr(mu_t)
    Phi_al  = torch.special.ndtr(alpha)

    beta  = v * s
    m_out = beta * phi_mt + m * Phi_mt

    # Restructured to avoid the m²·Φ² cancellation:
    # var = e2 - m_out²
    #     = (m²+v)·(Φ²+corr) + t2 + t3 - (β·φ + m·Φ)²
    #     = v·Φ² + (m²+v)·corr - β²·φ² - 2·β·φ·m·Φ + t2 + t3
    # Every term carries an explicit v or corr factor → exact 0 when v=0.
    # t2 and t3 are O(v) but were built through v*(2+v) and v*v, which overflow
    # float32 at v > 1.8e19 — decades below where the terms themselves would.
    # Keeping every factor bounded ((2+v)*s_sq lies in [1, 2]; beta = v*s grows like
    # sqrt(v)) is the same arithmetic to round-off and holds to v ~ 1e38.
    corr  = _bvn_corr(mu_t ** 2, rho_p)
    t2    = 2.0 * mu_t * v * ((2.0 + v) * s_sq) * phi_mt * Phi_al
    t3    = beta ** 2 / (math.pi * torch.sqrt(one_plus_2v)) * torch.exp(-m * m / one_plus_2v)
    var   = (
        v * Phi_mt ** 2
        + (m ** 2 + v) * corr
        - beta ** 2 * phi_mt ** 2
        - 2.0 * beta * phi_mt * m * Phi_mt
        + t2 + t3
    )

    return m_out, torch.clamp(var, min=0.0)


def gelu_delta(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Analytical GELU derivative: GELU(x) = x * Φ(x), so GELU'(x) = Φ(x) + x * φ(x)
    derivative = torch.special.ndtr(m) + m * _phi(m)
    output_var = derivative * derivative * v
    return output_var


def tanh_moments(m: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Mean and variance of tanh(x), x ~ N(m, v), by Gauss-Hermite quadrature. The probit
    # reduction tanh(x) = 2 sig(2x) - 1 gives 6/pi^2 of the variance as v -> 0 and
    # overshoots the tails up to 440x. 128 nodes:
    # relative variance error <= 2e-4 up to sigma = 3, 5e-3 at sigma = 5.
    z, w = m.new_tensor(TANH_GH[0]), m.new_tensor(TANH_GH[1])
    f = torch.tanh(m.unsqueeze(-1) + v.clamp(min=0).sqrt().unsqueeze(-1) * z)
    mean = (f * w).sum(-1)
    return mean, ((f - mean.unsqueeze(-1)) ** 2 * w).sum(-1)


def tanh_delta(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Analytical tanh derivative: tanh'(x) = 1 - tanh²(x)
    derivative = 1 - torch.tanh(m)**2
    output_var = derivative * derivative * v
    return output_var


# ── the registry and the layer ────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ActivationMaps:
    """The moment maps of one activation function. exact: (m, v) -> (mean, var), its closed form (tanh: its
    quadrature); delta: (m, v) -> the first-order variance. key names the fused op of `exact` (config.moment_ops)."""
    key: str
    exact: Callable
    delta: Callable


RELU = ActivationMaps("relu", relu_moments, relu_delta)
GELU = ActivationMaps("gelu", gelu_moments, gelu_delta)
TANH = ActivationMaps("tanh", tanh_moments, tanh_delta)
HEAVISIDE = ActivationMaps("heaviside", heaviside_moments, heaviside_delta)
ACTIVATIONS: dict[type, ActivationMaps] = {nn.ReLU: RELU, nn.GELU: GELU, nn.Tanh: TANH, Heaviside: HEAVISIDE}
EXACT_BY_KEY = {"relu": relu_moments, "gelu": gelu_moments, "tanh": tanh_moments, "heaviside": heaviside_moments}


def activation_maps(fn: nn.Module) -> ActivationMaps | None:
    """The moment maps of fn's type (Hugging Face's GELUActivation is the GELU); None if it has none."""
    from transformers.activations import GELUActivation  # here: the LLM venvs import this module, never this call
    return GELU if type(fn) is GELUActivation else ACTIVATIONS.get(type(fn))


class ActivationFunctionCVP(MapMixin, nn.Module):
    """y = f(x) for an elementwise activation module f under maps.activation_method: the maps of f's type
    (ACTIVATIONS), or the Delta method by autograd for a type without maps. map_name names the map in use."""
    MAP_KIND = "act"
    inv_sqrt_pi = _INV_SQRT_2PI   # read by covariance.ActivationCovMixin

    def __init__(self, activation_function: nn.Module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activation_function = activation_function
        self.name = activation_function.__class__.__name__.lower()   # covariance.ActivationCovMixin dispatches on it
        self.moments = activation_maps(activation_function)
        self._bind_maps()
        if self.moments is GELU:   # the opaque exact-GELU op compiled before any forward (compiled.prewarm)
            prewarm("gelu")

    def set_maps(self, maps) -> None:
        self.maps = maps
        self._bind_maps()

    def _bind_maps(self) -> None:
        """The map's implementation from self.maps.activation_method."""
        method = self.maps.activation_method
        if method == ActivationMethod.MEAN:
            self._act_forward_fn, how = self._mean, "mean"
        elif self.moments is None:
            self._act_forward_fn, how = self._autograd_delta, "autograd_delta"
        elif method == ActivationMethod.DELTA:
            self._act_forward_fn, how = self._delta, "delta"
        else:   # EXACT
            self._act_forward_fn, how = self._exact, "exact"
        self.map_name = how if self.moments is None or how == "mean" else f"{self.moments.key}_{how}"

    def _mean(self, m, v):
        return ParamPair(mean=self.activation_function(m), var=torch.zeros_like(v))

    def _delta(self, m, v):
        return ParamPair(mean=self.activation_function(m), var=self.moments.delta(m, v))

    def _exact(self, m, v):
        key = self.moments.key
        mean, var = activation_moments(m, v, key) if moment_op_applies(key, m, v) else self.moments.exact(m, v)
        return ParamPair(mean=mean, var=var)

    def _autograd_delta(self, m, v):
        logger.warning("Activation function %s has no moment map, using the Delta method with autograd.", self.name)
        fn = self.activation_function
        return delta_moments(module_fn(fn), ParamPair(m, v), random_params(fn), elementwise=True)

    def forward(self, hidden_states: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(self.activation_function(hidden_states.mean))
        return chunked_over_batch(lambda x: self._act_forward_fn(x.mean, x.var), hidden_states, config.activation_chunk)


# ── gated: SwiGLU (Llama MLP) ─────────────────────────────────────────────────────────────────────────────────────
#
# SwiGLU (Llama MLP) with diagonal mean / variance propagation.
#
# h = SiLU(g) * u,    g = W_g x,  u = W_u x,    out = W_d h
#
# With x ~ N(m, diag(v)), the pair (g_j, u_j) is exactly jointly Gaussian per output unit j.
# `swiglu_cvp` computes the pair's moments and `swiglu_moments` the moments of h by one of two maps,
# "delta" or "quadrature". Usage: `out = swiglu_cvp(x, w_gate, w_up, "quadrature")`, then the down projection.

SWIGLU_METHODS = ("delta", "quadrature")
GH_NODES = 32   # 16 nodes: 1.6e-2 relative variance error at gate sigma 3; 32 nodes: 7e-4


def swiglu_moments(gate: ParamPair, up: ParamPair, cov_gu: torch.Tensor, method: str,
        nodes: int = GH_NODES) -> ParamPair:
    """Moments of SiLU(g) * u for per-unit jointly Gaussian (g, u) with covariance `cov_gu`.

    - "delta": first-order Taylor in (g, u), no cross term:
        mean = SiLU(m_g) m_u,  var = (SiLU'(m_g) m_u)^2 v_g + SiLU(m_g)^2 v_u
    - "quadrature": exact under the joint Gaussian, by K-node Gauss-Hermite quadrature over g:
        g = m_g + s_g z,  u | z ~ N(m_u + b z, v_u - b^2),  b = Cov(g, u) / s_g
        E[h]   = E_z[SiLU(g) (m_u + b z)]
        Var[h] = E_z[(SiLU(g) (m_u + b z) - E[h])^2] + E_z[SiLU(g)^2] (v_u - b^2)
        A centred second pass avoids the E[h^2] - E[h]^2 cancellation. At zero variance it gives SiLU(m_g) m_u.

    A GELU-based "exact" map (SiLU(g) ~ GELU(c g) / c) is not offered: its zero-variance mean is
    m_g Phi(c m_g) m_u, so the twin would not reproduce the network.
    """
    if method == "delta":
        silu_m = F.silu(gate.mean)
        sg = torch.sigmoid(gate.mean)
        d_silu = sg * (1.0 + gate.mean * (1.0 - sg))
        return ParamPair(silu_m * up.mean, (d_silu * up.mean) ** 2 * gate.var + silu_m ** 2 * up.var)
    if method != "quadrature":
        raise ValueError(f"unknown SwiGLU method {method!r}, expected one of {SWIGLU_METHODS}")
    z, w = _gh(nodes, gate.mean)
    s_g = gate.var.clamp(min=0).sqrt()
    s_u = up.var.clamp(min=0).sqrt()
    # b = Cov / s_g is the limit 0 at s_g = 0 (then Cov = 0 too); |b| <= s_u is Cauchy-Schwarz,
    # clamped only against round-off.
    b = torch.where(s_g > 0, cov_gu / s_g.clamp(min=torch.finfo(s_g.dtype).tiny), torch.zeros_like(s_g))
    b = torch.minimum(torch.maximum(b, -s_u), s_u)
    f = F.silu(gate.mean.unsqueeze(-1) + s_g.unsqueeze(-1) * z)          # [..., K]
    cond_u = up.mean.unsqueeze(-1) + b.unsqueeze(-1) * z               # E[u | z]
    prod = f * cond_u
    mean = (prod * w).sum(-1)
    var = ((prod - mean.unsqueeze(-1)) ** 2 * w).sum(-1) + (f ** 2 * w).sum(-1) * (up.var - b ** 2).clamp(min=0)
    return ParamPair(mean, var)


def swiglu_cvp(x: ParamPair, w_gate: torch.Tensor, w_up: torch.Tensor, method: str,
        nodes: int = GH_NODES) -> ParamPair:
    """SiLU(W_g x) * (W_u x) for diagonal-Gaussian x (bias-free, as in Llama).

    g ~ N(W_g m, W_g^2 v), u ~ N(W_u m, W_u^2 v) and Cov(g_j, u_j) = sum_i W_g,ji W_u,ji v_i.
    The covariances across units are dropped downstream.
    """
    gate = ParamPair(x.mean @ w_gate.T, x.var @ (w_gate ** 2).T)
    up = ParamPair(x.mean @ w_up.T, x.var @ (w_up ** 2).T)
    cov_gu = x.var @ (w_gate * w_up).T if method == "quadrature" else None
    return swiglu_moments(gate, up, cov_gu, method, nodes)
