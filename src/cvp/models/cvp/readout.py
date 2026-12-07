"""The output moment maps: a softmax or sigmoid of Gaussian logits.

- `final_softmax`: the classification readout of a map set (mean, probit, mf0 or sampled softmax).
- `sigmoid_moments`, `sampled_sigmoid`: the sigmoid readouts of the VQA heads.
- `mf0_expectation`: the mean-field softmax expectation (the mf0 readout).
"""
import math

import torch
import torch.nn.functional as F

from cvp.models.cvp.attention import can_fuse
from cvp.models.cvp.config import FinalSoftmaxApproximation, MapConfig, config
from cvp.models.cvp.pair import ParamPair, is_compiling

SIGMOID_SQLAMBDA = 3 / math.pi ** 2   # the probit approximation's scale (Daunizeau; Bishop's is pi / 8)


def sigmoid_moments(input_dist: ParamPair) -> ParamPair:
    inv_beta_factor = torch.rsqrt(1 + SIGMOID_SQLAMBDA * input_dist.var)
    """Return probit-approximated logits (no softmax applied)."""
    output_mean = torch.sigmoid(input_dist.mean * inv_beta_factor)
    output_var = output_mean * (1 - output_mean) * (1 - inv_beta_factor)
    return ParamPair(output_mean, output_var)

def sampled_sigmoid(x: ParamPair, n: int) -> torch.Tensor:
    """The mean of sigmoid(z) over n draws z ~ N(x.mean, x.var), final_softmax_chunk draws at a time: CVP's VQA output
    (the specs' FINAL_SIGMOID sampling)."""
    std = x.var.clamp(min=0).sqrt()
    c = config.final_softmax_chunk or n
    total = torch.zeros_like(x.mean)
    for start in range(0, n, c):
        e = torch.randn(min(c, n - start), *x.mean.shape, device=x.mean.device, dtype=x.mean.dtype)
        total = total + torch.sigmoid(x.mean.unsqueeze(0) + std.unsqueeze(0) * e).sum(0)
    return total / n


def mf0_expectation(logits: ParamPair, chunk_size: int = 32, lambda_param: float = SIGMOID_SQLAMBDA) -> torch.Tensor:
    tau = torch.rsqrt(1.0 + lambda_param * logits.var)

    m_exp = logits.mean.unsqueeze(-2)
    N= logits.mean.shape[-1]
    out = torch.empty_like(logits.mean)
    for i in range(0, N, chunk_size):
        sk = tau[..., i : i + chunk_size]
        lse = torch.logsumexp(m_exp * sk.unsqueeze(-1), dim=-1)
        out[..., i : i + chunk_size] = torch.exp(sk * logits.mean[..., i : i + chunk_size] - lse)

    return out / out.sum(dim=-1, keepdim=True)

def _chunk_sum(mu: torch.Tensor, std: torch.Tensor, c: int) -> torch.Tensor:
    """sum over c draws of softmax(mu + std * eps), eps ~ N(0, 1): one sampled-output chunk."""
    return F.softmax(mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(c, *mu.shape, device=mu.device, dtype=mu.dtype),
        dim=-1).sum(0)


_FUSED_CHUNK: dict = {}
_FUSED_DRAW_BYTES = 64 * 2**20   # the draws of one fused output chunk, as if materialised (CIFAR-10: all 1000
#                                draws in one call; ResNet-50 on ImageNet, batch 128: 131 draws)


def _fused_chunk_sum(mu: torch.Tensor, std: torch.Tensor, c: int) -> torch.Tensor:
    if "fn" not in _FUSED_CHUNK:
        _FUSED_CHUNK["fn"] = torch.compile(_chunk_sum, dynamic=False)
    return _FUSED_CHUNK["fn"](mu, std, c)


def _fused_draws_apply(*tensors: torch.Tensor) -> bool:
    """The fused sampled output applies: switched on, CUDA, no gradient needed (the fits keep the eager loop), and not
    already inside a compiled graph (there Inductor fuses the eager loop itself)."""
    return config.fused_output_draws and not is_compiling() and can_fuse(*tensors)


def final_softmax(logits: "ParamPair", eps: torch.Tensor | None = None, maps: MapConfig = config) -> torch.Tensor:
    """Apply the final classification softmax of `maps` (default: the global config) to a logit ParamPair."""
    method = maps.final_softmax_method
    if method == FinalSoftmaxApproximation.MEAN:
        return F.softmax(logits.mean, dim=-1)
    if method == FinalSoftmaxApproximation.PROBIT:
        tau = torch.rsqrt(1.0 + SIGMOID_SQLAMBDA * logits.var)
        return F.softmax(logits.mean * tau, dim=-1)
    if method == FinalSoftmaxApproximation.MF0:
        return mf0_expectation(logits)
    if method == FinalSoftmaxApproximation.SAMPLING:
        n = maps.final_softmax_samples
        std = logits.var.clamp(min=0).sqrt()
        if eps is None and config.final_softmax_chunk:   # peak memory of one chunk of draws instead of all n
            total = torch.zeros_like(logits.mean)
            if _fused_draws_apply(logits.mean, std):   # inference: each chunk one fused kernel that draws its own random
                # numbers, so no eps tensor exists; the same estimator with other random numbers. A chunk holds as many
                # draws as fit in _FUSED_DRAW_BYTES (at least final_softmax_chunk): few launches for small outputs
                c = max(config.final_softmax_chunk, _FUSED_DRAW_BYTES // (logits.mean.numel() * logits.mean.element_size()))
                for start in range(0, n, c):
                    total = total + _fused_chunk_sum(logits.mean, std, min(c, n - start))
                return total / n
            for start in range(0, n, config.final_softmax_chunk):
                e = torch.randn(min(config.final_softmax_chunk, n - start), *logits.mean.shape, device=logits.mean.device,
                    dtype=logits.mean.dtype)
                total = total + F.softmax(logits.mean.unsqueeze(0) + std.unsqueeze(0) * e, dim=-1).sum(0)
            return total / n
        if eps is None:
            eps = torch.randn(n, *logits.mean.shape, device=logits.mean.device, dtype=logits.mean.dtype)
        return F.softmax(logits.mean.unsqueeze(0) + std.unsqueeze(0) * eps[:n], dim=-1).mean(0)
    raise ValueError(f"Unknown final softmax method: {method}")


