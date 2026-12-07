"""Full covariance propagation for the moment-map layers.

Contains CovPair (full covariance analogue of ParamPair) and mixin classes that add
cov_forward() to LinearLayerCVP and ActivationFunctionCVP.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from cvp.models.cvp.pair import ParamPair
from cvp.models.cvp.readout import SIGMOID_SQLAMBDA

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CovPair
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CovPair:
    """Data structure for full covariance propagation through the CLS token only.

    Unlike ParamPair which carries a diagonal variance for every token,
    CovPair maintains a full covariance matrix for the CLS token (position 0)
    and stores *nothing* for all other tokens, saving memory.

    Shapes (transformer context):
        mean: [batch, seq, hidden]   – full sequence means (deterministic for non-CLS)
        cov:  [batch, hidden, hidden] – covariance of the CLS token only

    Attention note: variance is NOT propagated through the softmax(Q·K) path.
    Uncertainty is only re-introduced when combining attention weights with values.
    All actual layer-by-layer propagation formulas are in the respective cov_forward
    methods of each moment-map layer; stubs raise NotImplementedError until implemented.
    """
    mean: torch.FloatTensor   # [batch, seq, hidden]
    cov: torch.FloatTensor    # [batch, hidden, hidden]

    @classmethod
    def from_mean(cls, mean: torch.FloatTensor) -> CovPair:
        """Initialize with zero covariance (fully deterministic CLS token)."""
        batch, _, hidden = mean.shape
        cov = torch.zeros(batch, hidden, hidden, device=mean.device, dtype=mean.dtype)
        return cls(mean=mean, cov=cov)

    @classmethod
    def from_param_pair(cls, pp: ParamPair) -> CovPair:
        """Promote a diagonal-variance ParamPair to CovPair.

        The CLS diagonal variance is placed on the diagonal of the covariance
        matrix; off-diagonal elements are zero (assumes uncorrelated hidden dims
        as starting point).
        """
        assert pp.var.ndim == 3, "Expected [batch, seq, hidden] tensor"
        cov = torch.diag_embed(pp.var[:, 0, :])  # [batch, hidden, hidden]
        return cls(mean=pp.mean, cov=cov)

    @property
    def cls_mean(self) -> torch.FloatTensor:
        """CLS token mean, shape [batch, hidden]."""
        return self.mean[:, 0, :]

    @property
    def shape(self):
        return self.mean.shape

    @property
    def ndim(self):
        return self.mean.ndim

    @property
    def device(self):
        return self.mean.device

    @property
    def dtype(self):
        return self.mean.dtype

    def __getitem__(self, index):
        mean_out = self.mean[index]
        if mean_out.ndim == 3:
            return CovPair(mean_out, self.cov[index if not isinstance(index, tuple) else index[0]])
        return mean_out

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other: CovPair | ParamPair | torch.Tensor | float) -> CovPair:
        if isinstance(other, CovPair):
            return CovPair(mean=self.mean + other.mean, cov=self.cov + other.cov)
        elif isinstance(other, ParamPair):
            extra_cov = torch.diag_embed(other.var[:, 0, :]) if other.var.ndim == 3 else 0
            return CovPair(mean=self.mean + other.mean, cov=self.cov + extra_cov)
        elif isinstance(other, (torch.Tensor, float, int)):
            return CovPair(mean=self.mean + other, cov=self.cov)
        return NotImplemented

    def __radd__(self, other: ParamPair | torch.Tensor | float) -> CovPair:
        if isinstance(other, ParamPair):
            return self.__add__(other)
        if isinstance(other, (torch.Tensor, float, int)):
            return CovPair(mean=other + self.mean, cov=self.cov)
        return NotImplemented

    def __mul__(self, other: torch.Tensor | float) -> CovPair:
        if isinstance(other, (int, float, torch.Tensor)):
            return CovPair(self.mean * other, self.cov * (other ** 2))
        return NotImplemented

    def __rmul__(self, other: torch.Tensor | float) -> CovPair:
        return self.__mul__(other)

    def __truediv__(self, other: torch.Tensor | float) -> CovPair:
        if isinstance(other, (int, float, torch.Tensor)):
            return CovPair(self.mean / other, self.cov / (other ** 2))
        return NotImplemented

    # ------------------------------------------------------------------
    # Tensor-like attribute delegation
    # ------------------------------------------------------------------

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(f"'CovPair' object has no attribute '{name}'")

        _passthrough = {
            "view", "reshape", "contiguous", "permute", "transpose",
            "expand", "flatten", "unsqueeze", "squeeze",
            "type_as", "float", "to", "clone",
        }
        if name in {"shape", "ndim", "size", "dim", "numel", "dtype", "device"}:
            attr = getattr(self.mean, name)
            return (lambda *a, **kw: attr(*a, **kw)) if callable(attr) else attr

        if name in _passthrough:
            def wrapper(*args, **kwargs):
                mean_out = getattr(self.mean, name)(*args, **kwargs)
                return CovPair(mean_out, self.cov) if isinstance(mean_out, torch.Tensor) else mean_out
            return wrapper

        if name in ("masked_fill", "masked_fill_"):
            def _mf(mask, value):
                return CovPair(self.mean.masked_fill(mask, value), self.cov)
            def _mf_(mask, value):
                self.mean.masked_fill_(mask, value)
                return self
            return _mf if name == "masked_fill" else _mf_

        if hasattr(self.mean, name):
            logger.debug("CovPair: delegating '%s' to mean only (cov unchanged)", name)
            attr = getattr(self.mean, name)
            if callable(attr):
                def wrapper(*args, **kwargs):
                    result = attr(*args, **kwargs)
                    return CovPair(result, self.cov) if isinstance(result, torch.Tensor) else result
                return wrapper
            return attr

        raise AttributeError(f"'CovPair' object has no attribute '{name}'")

    # ------------------------------------------------------------------
    # Torch function protocol
    # ------------------------------------------------------------------

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if func is F.dropout:
            return args[0]

        if func in {torch.cat, torch.stack}:
            tensors = args[0]
            means = [t.mean if isinstance(t, (CovPair, ParamPair)) else t for t in tensors]
            mean_out = func(means, **kwargs)
            for t in tensors:
                if isinstance(t, CovPair):
                    return CovPair(mean_out, t.cov)
            return mean_out

        if func is F.softmax:
            cp = args[0]
            return CovPair(F.softmax(cp.mean, *args[1:], **kwargs), cp.cov * 0)

        if func in {torch.bmm, torch.matmul, torch.mm}:
            a, b = args
            a_m = a.mean if isinstance(a, (CovPair, ParamPair)) else a
            b_m = b.mean if isinstance(b, (CovPair, ParamPair)) else b
            return a_m @ b_m

        raise TypeError(f"CovPair: torch function '{func.__name__}' not supported")


# ─────────────────────────────────────────────────────────────────────────────
# Mixin: Linear layer covariance
# ─────────────────────────────────────────────────────────────────────────────

class LinearCovMixin:
    """Adds cov_forward() to LinearLayerCVP."""

    def cov_forward(self, hidden_states: CovPair) -> CovPair:
        """Propagate full CLS covariance through a linear layer.

        Mean (all tokens):  mean_out = mean_in @ W^T + b

        CLS covariance (Σ_in: [batch, in, in] → Σ_out: [batch, out, out]):
            Σ_out = W Σ_in W^T
                    + diag( w_var @ (diag(Σ_in) + μ_cls²) )
                    + diag( b_var )
        """
        W = self.weight        # [out, in]
        cov = hidden_states.cov                                         # [batch, in, in]
        cls_mean = hidden_states.cls_mean                               # [batch, in]

        mean_out = hidden_states.mean @ W.T
        if self.bias is not None:
            mean_out = mean_out + self.bias

        term1 = torch.einsum("oi, bij, kj -> bok", W, cov, W)

        input_sm_diag = torch.diagonal(cov, dim1=-2, dim2=-1) + cls_mean ** 2
        diag_term = input_sm_diag @ self.weight_var.T
        if self.bias_var is not None:
            diag_term = diag_term + self.bias_var

        out_cov = term1 + torch.diag_embed(diag_term)
        return CovPair(mean=mean_out, cov=out_cov)


# ─────────────────────────────────────────────────────────────────────────────
# Mixin: Activation function covariance
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid_derivative_coeffs(max_order: int) -> list[list[float]]:
    """The coefficients of P_n with d^n/dx^n sigmoid(x) = P_n(sigmoid(x)), n = 1..max_order:
    P_{n+1}(p) = p(1-p) d/dp P_n(p), P_1(p) = p(1-p)."""
    if max_order <= 0:
        return []

    coeffs: list[list[float]] = [[0.0, 1.0, -1.0]]  # P1(p) = p - p^2
    for _ in range(2, max_order + 1):
        prev = coeffs[-1]
        d_prev = [i * prev[i] for i in range(1, len(prev))]  # d/dp P_n

        p_times = [0.0] + d_prev
        p2_times = [0.0, 0.0] + d_prev

        n = max(len(p_times), len(p2_times))
        nxt = [0.0] * n
        for i in range(n):
            if i < len(p_times):
                nxt[i] += p_times[i]
            if i < len(p2_times):
                nxt[i] -= p2_times[i]

        while len(nxt) > 1 and abs(nxt[-1]) < 1e-12:
            nxt.pop()
        coeffs.append(nxt)

    return coeffs


HERMITE_ORDER = 5           # the Hermite order of ActivationCovMixin's sigmoid / GELU expansion
HERMITE_MAX_GAMMA = 1000    # the clamp on gamma that keeps order 5 free of NaNs
SIGMOID_COEFFS = sigmoid_derivative_coeffs(HERMITE_ORDER)


class ActivationCovMixin:
    """Adds cov_forward() and all covariance propagation helpers to ActivationFunctionCVP."""

    @staticmethod
    def _eval_poly(coeffs: list[float], x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for c in reversed(coeffs):
            out = out * x + c
        return out

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * x * x) * self.inv_sqrt_pi

    def _sigmoid_derivatives(self, m: torch.Tensor) -> list[torch.Tensor]:
        p = torch.sigmoid(m)
        return [self._eval_poly(coeffs, p) for coeffs in SIGMOID_COEFFS]

    def _gelu_cov(self, m: torch.Tensor, cov: torch.Tensor):
        """Full covariance GELU propagation — Wright et al. 2024, Hermite order K.

            Σ_out = (Σ ⊙ c1⊗c1) + Σ_{k=2}^K (Σ^{⊙k} / k!) ⊙ fk⊗fk
        """
        v      = torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=1e-8)
        zeta   = torch.rsqrt(1.0 + v)
        gamma  = m * zeta
        alpha_s = v.sqrt() * zeta
        phi_g  = self._phi(gamma)

        m_out = m * torch.special.ndtr(gamma) + v * zeta * phi_g

        c1      = torch.special.ndtr(gamma) + (1 - alpha_s ** 2) * gamma * phi_g
        cov_out = cov * (c1.unsqueeze(-1) * c1.unsqueeze(-2))

        gamma_c = gamma.clamp(min=-HERMITE_MAX_GAMMA, max=HERMITE_MAX_GAMMA)
        He      = [torch.special.hermite_polynomial_he(gamma_c, i) for i in range(HERMITE_ORDER + 1)]
        cov_k   = cov
        for k in range(2, HERMITE_ORDER + 1):
            cov_k    = cov_k * cov
            fk       = zeta ** (k - 1) * (He[k - 2] - (1 - alpha_s ** 2) * He[k]) * phi_g
            cov_out  = cov_out + (cov_k / math.factorial(k)) * (fk.unsqueeze(-1) * fk.unsqueeze(-2))

        return m_out, cov_out

    def _relu_cov(self, m: torch.Tensor, cov: torch.Tensor):
        """ReLU covariance propagation — two-term Hermite series.

            E[z_i]        = μ_i Φ(α_i) + σ_i φ(α_i)
            Cov(z_i, z_j) ≈ Σ_ij Φ_i Φ_j  (k=1)
                            + 0.5 Σ_ij² (φ_i/σ_i)(φ_j/σ_j)  (k=2)
        """
        sigma = torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=1e-8).sqrt()
        alpha = m / sigma
        Phi   = torch.special.ndtr(alpha)
        phi   = self._phi(alpha)

        m_out = m * Phi + sigma * phi

        k1 = cov * (Phi.unsqueeze(-1) * Phi.unsqueeze(-2))
        phi_over_sigma = phi / sigma
        k2 = 0.5 * (cov ** 2) * (phi_over_sigma.unsqueeze(-1) * phi_over_sigma.unsqueeze(-2))

        return m_out, k1 + k2

    def _sigmoid_cov(self, m: torch.Tensor, cov: torch.Tensor):
        """Sigmoid covariance propagation via sigma-free derivative series.

            Cov(z_i, z_j) ≈ Σ_{k=1}^K [Cov(x_i, x_j)^k / k!] *
                            [d^k sigma(mu_i)/dmu_i^k] * [d^k sigma(mu_j)/dmu_j^k]

        Mean uses the Daunizeau-style approximation as sigmoid_moments.
        """
        v = torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=0.0)
        inv_beta_factor = torch.rsqrt(1 + SIGMOID_SQLAMBDA * v)
        m_eff = m * inv_beta_factor
        m_out = torch.sigmoid(m_eff)

        if HERMITE_ORDER <= 0:
            return m_out, torch.zeros_like(cov)

        derivs_eff = self._sigmoid_derivatives(m_eff)
        cov_out = torch.zeros_like(cov)
        cov_k = cov
        for order, d_eff_k in enumerate(derivs_eff, start=1):
            d_k = (inv_beta_factor ** order) * d_eff_k
            if order > 1:
                cov_k = cov_k * cov
            cov_out = cov_out + (cov_k / math.factorial(order)) * (
                d_k.unsqueeze(-1) * d_k.unsqueeze(-2)
            )

        return m_out, cov_out

    def _tanh_cov(self, m: torch.Tensor, cov: torch.Tensor):
        """Tanh covariance propagation via tanh(x)=2*sigmoid(2x)-1."""
        v = torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=0.0)
        inv_beta_factor = torch.rsqrt(1 + 4 * SIGMOID_SQLAMBDA * v)
        m_eff = 2 * m * inv_beta_factor
        m_out = 2 * torch.sigmoid(m_eff) - 1

        if HERMITE_ORDER <= 0:
            return m_out, torch.zeros_like(cov)

        derivs_eff = self._sigmoid_derivatives(m_eff)
        cov_out = torch.zeros_like(cov)
        cov_k = cov
        for order, d_eff_k in enumerate(derivs_eff, start=1):
            d_k = 2 * ((2 * inv_beta_factor) ** order) * d_eff_k
            if order > 1:
                cov_k = cov_k * cov
            cov_out = cov_out + (cov_k / math.factorial(order)) * (
                d_k.unsqueeze(-1) * d_k.unsqueeze(-2)
            )

        return m_out, cov_out

    @torch.inference_mode(False)
    @torch.enable_grad()
    def _delta_cov(self, m: torch.Tensor, cov: torch.Tensor):
        """Delta-method covariance fallback for arbitrary element-wise activations.

            Cov_out[i,j] = g'(μ_i) * Cov_in[i,j] * g'(μ_j)
        """
        m_grad = m.detach().clone().requires_grad_()
        m_out  = self.activation_function(m_grad)
        m_out.backward(torch.ones_like(m_out))
        deriv   = m_grad.grad
        cov_out = (deriv.unsqueeze(-1) * deriv.unsqueeze(-2)) * cov
        return m_out.detach(), cov_out

    def cov_forward(self, hidden_states: CovPair) -> CovPair:
        """Propagate full CLS covariance through an activation function.

        Non-CLS tokens: activation applied deterministically to their means.
        CLS token: full covariance propagation using the appropriate analytic method.
        """
        cls_mean = hidden_states.cls_mean
        cov      = hidden_states.cov

        if "gelu" in self.name:
            cls_mean_out, cov_out = self._gelu_cov(cls_mean, cov)
        elif "relu" in self.name:
            cls_mean_out, cov_out = self._relu_cov(cls_mean, cov)
        elif "sigmoid" in self.name:
            cls_mean_out, cov_out = self._sigmoid_cov(cls_mean, cov)
        elif "tanh" in self.name:
            cls_mean_out, cov_out = self._tanh_cov(cls_mean, cov)
        else:
            logger.warning("Activation function %s not analytically implemented for covariance propagation, using Delta method with autograd.", self.name)
            cls_mean_out, cov_out = self._delta_cov(cls_mean, cov)

        mean_out = self.activation_function(hidden_states.mean).clone()
        mean_out[:, 0, :] = cls_mean_out

        return CovPair(mean=mean_out, cov=cov_out)
