"""Generic moment maps for porting a new model; no model falls back to them silently.

- `VarianceScale`: CVP's trainable scale on the variance of a pair (per layer or per channel);
    `variance_scales(model)` collects their parameters for the label-free fit.
- `ElementwiseCVP`: the moments of any elementwise function, by Gauss-Hermite quadrature or the delta map.
- `delta_moments`, `DeltaModuleCVP`: the delta map of any differentiable function of the input and the weights, from
    exact Jacobians (one per input of the batch: small layers only).
- `sampled_moments`, `SampledModuleCVP`: the mean and variance of draws of the input and the weights pushed through
    any function or module.

A function here is fn(params, *inputs): `params` maps a name to a weight tensor, the inputs are batch-first. The random
weights of a module are its parameters `<name>` that have a `<name>_var` partner (`random_params`). The input and the
weights are independent. A dedicated moment map (activations, norms, ...) is cheaper and, where it is a closed form,
exact.

    y = SampledModuleCVP(layer, n_samples=256)(ParamPair(mean, var))
"""
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.pair import ParamPair

ELEMENTWISE_METHODS = ("quadrature", "delta")
SCALE_MODES = ("scale", "offset", "affine", "affstd")
STD_EPS = 1e-12   # "affstd": sqrt(var + STD_EPS) keeps the gradient finite where a propagated variance is exactly 0

Fn = Callable[..., torch.Tensor]   # fn(params, *inputs) -> output; params: name -> tensor; inputs batch-first


def _gh(k: int, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Probabilists' Gauss-Hermite nodes and weights normalised to sum 1 (E over N(0, 1))."""
    z, w = np.polynomial.hermite_e.hermegauss(k)
    return (torch.tensor(z, dtype=ref.dtype, device=ref.device),
        torch.tensor(w / w.sum(), dtype=ref.dtype, device=ref.device))


class VarianceScale(nn.Module):
    """CVP's trainable scale on the variance of a (mean, variance) pair; the mean passes unchanged.

    The parameter log_T is the logarithm of the scale T on the standard deviation, so that the variance is multiplied
    by kappa = T^2, and kappa = 1 at initialisation. It holds one scale for the layer, or with `per_channel` one per
    channel of the `channels` wide channel axis: axis 1 of a 4-D input [B, C, H, W], the last axis otherwise.

    `mode` selects what the parameter does (SCALE_MODES): "scale", the default; "offset": var + softplus(b) with
    log_T holding b; "affine": T^2 var + softplus(b) with log_T holding the pair [log T, b]; "affstd": the same pair
    on the standard deviation, (T sqrt(var) + softplus(b))^2."""

    def __init__(self, channels: int = 1, per_channel: bool = False):
        super().__init__()
        self.channels, self.mode = channels, "scale"
        self.log_T = nn.Parameter(torch.zeros(channels if per_channel else 1))

    @property
    def kappa(self) -> torch.Tensor:
        """The factor on the variance in mode "scale"."""
        return (2 * self.log_T).exp()

    def forward(self, x: ParamPair) -> ParamPair:
        if self.mode == "affstd":
            std = self.log_T[0].exp() * (x.var + STD_EPS).sqrt() + F.softplus(self.log_T[1])
            return ParamPair(x.mean, std * std)
        if self.mode == "affine":
            return ParamPair(x.mean, x.var * self.log_T[0].exp() ** 2 + F.softplus(self.log_T[1]))
        if self.mode == "offset":
            return ParamPair(x.mean, x.var + F.softplus(self.log_T))
        T = self.log_T.exp()
        if x.var.ndim == 4:
            T = T[:, None, None]            # [C] scales the channels of [B, C, H, W], not the width axis
        return ParamPair(x.mean, x.var * T ** 2)

def variance_scales(model: nn.Module) -> list[nn.Parameter]:
    """The parameters of every VarianceScale in `model`, the only ones the label-free fit trains."""
    return [m.log_T for m in model.modules() if isinstance(m, VarianceScale)]


class ElementwiseCVP(nn.Module):
    """y = fn(x) for an elementwise `fn` and x ~ N(mean, var) per unit."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor], method: str = "quadrature", nodes: int = 64):
        super().__init__()
        if method not in ELEMENTWISE_METHODS:
            raise ValueError(f"unknown method {method!r}, expected one of {ELEMENTWISE_METHODS}")
        self.fn, self.method, self.nodes = fn, method, nodes

    def forward(self, x: ParamPair) -> ParamPair:
        if self.method == "delta":
            return delta_moments(lambda p, v: self.fn(v), x, {}, elementwise=True)
        z, w = _gh(self.nodes, x.mean)
        std = x.var.clamp(min=0).sqrt()
        m1, m2 = torch.zeros_like(x.mean), torch.zeros_like(x.mean)
        for z_k, w_k in zip(z, w):          # one node at a time: `nodes` evaluations of fn, no extra memory
            f = self.fn(x.mean + std * z_k)
            m1, m2 = m1 + w_k * f, m2 + w_k * f * f
        return ParamPair(m1, (m2 - m1 * m1).clamp(min=0))


def random_params(module: nn.Module) -> dict[str, ParamPair]:
    """The parameters of `module` that have a `<name>_var` partner, as (mean, variance) pairs by their dotted name."""
    out = {}
    for prefix, sub in module.named_modules():
        for name, p in sub.named_parameters(recurse=False):
            var = getattr(sub, f"{name}_var", None)
            if var is not None:
                out[f"{prefix}.{name}" if prefix else name] = ParamPair(p, var)
    return out


def module_fn(module: nn.Module) -> Fn:
    """fn(params, x) = module(x) with the tensors of `params` in place of the module's parameters of those names."""
    return lambda params, x: torch.func.functional_call(module, params, (x,))


def delta_moments(fn: Fn, x: ParamPair, params: dict[str, ParamPair], elementwise: bool = False) -> ParamPair:
    """The delta map of y = fn(params, x): mean fn(mean params, mean x), variance
    Var(y_i) = sum_j (dy_i / dx_j)^2 Var(x_j) + sum_k (dy_i / dtheta_k)^2 Var(theta_k), from exact Jacobians.

    The input part is one Jacobian per input of the batch (`fn` must act on each input independently); `elementwise`
    (y_i depends on x_i only) gets it from one jvp instead, f'(mean)^2 Var(x). The map drops every product of two
    variances, e.g. the Var(W) Var(x) term of a linear layer."""
    with torch.inference_mode(False), torch.enable_grad():   # an inference tensor cannot enter a Jacobian
        mu = x.mean.clone()
        p_mu = {k: p.mean.clone() for k, p in params.items()}
        if elementwise:
            y, dy = torch.func.jvp(lambda v: fn(p_mu, v), (mu,), (torch.ones_like(mu),))
            var = dy ** 2 * x.var
        else:
            y = fn(p_mu, mu)
            jac = torch.func.vmap(torch.func.jacrev(lambda v: fn(p_mu, v[None])[0]))(mu)   # [B, *out, *in]
            batch = mu.shape[0]
            var = (jac.reshape(batch, y[0].numel(), -1) ** 2 @ x.var.reshape(batch, -1, 1)).reshape(y.shape)
        if params:
            jac_p = torch.func.jacrev(lambda p: fn(p, mu))(p_mu)
            for k, p in params.items():   # jac_p[k]: [*y.shape, *param]
                var = var + (jac_p[k] ** 2 * p.var).reshape(*y.shape, -1).sum(-1)
    return ParamPair(y, var)


def _draw(p: ParamPair, lead: tuple[int, ...]) -> torch.Tensor:
    eps = torch.randn(lead + p.mean.shape, dtype=p.mean.dtype, device=p.mean.device)
    return p.mean + eps * p.var.sqrt()


def sampled_moments(fn: Fn, inputs: Sequence[ParamPair], params: dict[str, ParamPair], n_draws: int,
        chunk: int | None = None, shared: bool = True) -> ParamPair:
    """The mean and unbiased variance over `n_draws` draws of y = fn(params, *inputs), each input and each weight
    drawn from its own Gaussian (diagonal, all independent).

    `fn` runs once per chunk of `chunk` draws (None: all draws at once), vmapped over the draws. `shared`: one weight
    draw serves the whole batch; otherwise every input of the batch gets its own (fn must then act on each input of
    the batch independently). Draw order: each input, then the weights in the order of `params`."""
    size = n_draws if chunk is None else chunk
    batch = inputs[0].mean.shape[0]
    if shared:
        run = torch.func.vmap(fn)
    else:
        run = torch.func.vmap(torch.func.vmap(lambda p, *xs: fn(p, *(v[None] for v in xs))[0]))
    count, mean, m2 = 0, None, None
    for start in range(0, n_draws, size):
        s = min(size, n_draws - start)
        xs = [_draw(x, (s,)) for x in inputs]
        ps = {k: _draw(p, (s,) if shared else (s, batch)) for k, p in params.items()}
        y = run(ps, *xs)
        y_mean = y.mean(0)
        y_m2 = ((y - y_mean) ** 2).sum(0)
        if mean is None:
            count, mean, m2 = s, y_mean, y_m2
        else:   # Chan et al.: merge the chunk's mean and sum of squares into the running ones
            delta, total = y_mean - mean, count + s
            mean = mean + delta * (s / total)
            m2 = m2 + y_m2 + delta ** 2 * (count * s / total)
            count = total
    return ParamPair(mean, m2 / (count - 1))


class DeltaModuleCVP(nn.Module):
    """y = module(x) by the delta map over the input and the module's random weights (`delta_moments`).

    `module` must act on each input of its batch (first dimension) independently; `elementwise` as in
    `delta_moments`."""

    def __init__(self, module: nn.Module, elementwise: bool = False):
        super().__init__()
        self.module, self.elementwise = module, elementwise

    def forward(self, x: ParamPair) -> ParamPair:
        return delta_moments(module_fn(self.module), x, random_params(self.module), self.elementwise)


class SampledModuleCVP(nn.Module):
    """y = module(x) by sampling the input and the module's random weights (`sampled_moments`)."""

    def __init__(self, module: nn.Module, n_samples: int = 128, chunk: int | None = None, shared: bool = True):
        super().__init__()
        self.module, self.n_samples, self.chunk, self.shared = module, n_samples, chunk, shared

    def forward(self, x: ParamPair) -> ParamPair:
        return sampled_moments(module_fn(self.module), (x,), random_params(self.module), self.n_samples, self.chunk,
            self.shared)
