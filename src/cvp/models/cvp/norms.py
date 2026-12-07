"""The normalization moment maps: `LayerNormCVP`, `rmsnorm_cvp`, `BatchNormCVP` and `FilterResponseNormCVP`.

LayerNorm, RMSNorm and FRN divide by a statistic of the input: the "linear" map (Streamlining) evaluates it at the
input mean, the "mf" map (CVP) at E[x^2] = mean^2 + var. BatchNorm at inference is a fixed affine map per channel.
"""
import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.config import LayerNormMethod, MapMixin, config
from cvp.models.cvp.generic import sampled_moments
from cvp.models.cvp.pair import ParamPair, calculate_dist_from_samples, sample_param_pair


class LayerNormCVP(MapMixin, nn.LayerNorm):
    MAP_KIND = "norm"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_var = nn.Parameter(torch.zeros_like(self.weight))
        self.bias_var = nn.Parameter(torch.zeros_like(self.bias)) if self.bias is not None else None
        self.D = self.weight.shape[-1]
        self._bind_maps()

    def set_maps(self, maps) -> None:
        self.maps = maps
        self._bind_maps()

    def _bind_maps(self) -> None:
        match self.maps.layernorm_method:
            case LayerNormMethod.MEAN:       self._forward_fn = self._mean_forward_impl
            case LayerNormMethod.SAMPLING:   self._forward_fn = self._sampling_forward_impl
            case LayerNormMethod.STREAMLINED: self._forward_fn = self._streamlined_forward_impl
            case LayerNormMethod.MF:        self._forward_fn = self._mf_forward_impl
            case _: raise ValueError(f"Unknown LayerNorm method: {self.maps.layernorm_method}")

    # Original Streamlined Approach
    # NOTE: This might deviate from the Streamlining codebase, but this is how to properly treat LayerNorm as an affine transformation in this framework!
    def streamlined_forward(self, hidden_states: ParamPair) -> ParamPair:
        m, v = hidden_states.mean, hidden_states.var

        # Cache intermediates to avoid recomputing m.mean() and m_centered inside m.var()
        m_mean = m.mean(dim=-1, keepdim=True)
        m_centered = m - m_mean
        s2 = (m_centered ** 2).mean(dim=-1, keepdim=True)
        scale = torch.rsqrt(s2 + self.eps)

        v_mean = v.mean(dim=-1, keepdim=True)
        mean_pre_affine = scale * m_centered
        var_pre_affine = scale ** 2 * ((1 - 2/self.D) * v + v_mean / self.D)

        if not self.elementwise_affine:
            mean_out, var_out = mean_pre_affine, var_pre_affine

        else:
            # Do the regular affine transformation
            mean_out = mean_pre_affine * self.weight + (0 if self.bias is None else self.bias)
            var_out = var_pre_affine * (self.weight**2 + self.weight_var) + mean_pre_affine**2 * self.weight_var + (0 if self.bias_var is None else self.bias_var)

        return mean_out, var_out

    def mf_forward(self, hidden_states: ParamPair) -> ParamPair:
        m, v = hidden_states.mean, hidden_states.var

        # Cache intermediates to avoid duplicate reductions
        m_mean = m.mean(dim=-1, keepdim=True)
        m_centered = m - m_mean
        v_mean = v.mean(dim=-1, keepdim=True)

        E_s2 = (1 - 1/self.D) * (v_mean + (m_centered ** 2).sum(dim=-1, keepdim=True) / (self.D - 1)) # key difference in our formula!
        scale = torch.rsqrt(E_s2 + self.eps)

        mean_pre_affine = scale * m_centered
        var_pre_affine = scale ** 2 * ((1 - 2/self.D) * v + v_mean / self.D)

        if not self.elementwise_affine:
            mean_out, var_out = mean_pre_affine, var_pre_affine

        else:
            # Do the regular affine transformation
            mean_out = mean_pre_affine * self.weight + (0 if self.bias is None else self.bias)
            var_out = var_pre_affine * (self.weight**2 + self.weight_var) + mean_pre_affine**2 * self.weight_var + (0 if self.bias_var is None else self.bias_var)

        return mean_out, var_out

    def _mean_forward_impl(self, hidden_states: ParamPair) -> ParamPair:
        return ParamPair(super().forward(hidden_states.mean), torch.zeros_like(hidden_states.var))

    def _streamlined_forward_impl(self, hidden_states: ParamPair) -> ParamPair:
        mean, var = self.streamlined_forward(hidden_states)
        return ParamPair(mean=mean, var=var)

    def _mf_forward_impl(self, hidden_states: ParamPair) -> ParamPair:
        mean, var = self.mf_forward(hidden_states)
        return ParamPair(mean=mean, var=var)

    def _sampling_forward_impl(self, hidden_states: ParamPair) -> ParamPair:
        # Its own draws, not generic.sampled_moments: on an A100 the vmapped generic map is 1.26x slower here.
        n = self.maps.layernorm_samples
        out = F.layer_norm(sample_param_pair(hidden_states, n), self.normalized_shape, eps=self.eps)
        shape = (n,) + (1,) * (out.dim() - 1 - len(self.normalized_shape)) + tuple(self.normalized_shape)
        if self.elementwise_affine:
            out = out * sample_param_pair(ParamPair(self.weight, self.weight_var), n).view(shape)
            if self.bias is not None:
                out = out + sample_param_pair(ParamPair(self.bias, self.bias_var), n).view(shape)
        return ParamPair(*calculate_dist_from_samples(out))

    def forward(self, hidden_states: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(F.layer_norm(hidden_states.mean, self.normalized_shape, self.weight, self.bias, self.eps))
        return self._forward_fn(hidden_states)

    @classmethod
    def from_layernorm(cls, layernorm: nn.LayerNorm):
        return cls(
            normalized_shape=layernorm.normalized_shape,
            eps=layernorm.eps,
            elementwise_affine=layernorm.elementwise_affine,
            device=layernorm.weight.device,
            dtype=layernorm.weight.dtype
            )


RMSNORM_METHODS = ("streamlined", "mvp")


def rmsnorm_cvp(x: ParamPair, weight: torch.Tensor, eps: float, method: str) -> ParamPair:
    """RMSNorm of a diagonal-Gaussian x; the maps differ only in where they evaluate r.

        streamlined   r^2 = mean(m^2) + eps                (variance-blind; Streamlining's linearisation)
        mvp           r^2 = mean(m^2) + mean(v) + eps      (E[x^2] = m^2 + v; CVP's mean-field map, "mf")

        mean = w * m / r,    var = w^2 * v / r^2

    It computes in float32 and casts back before the weight, as HF does. Raises ValueError for an unknown method.
    """
    m, v = x.mean.float(), x.var.float()
    ms = m.pow(2).mean(-1, keepdim=True)
    if method == "mvp":
        ms = ms + v.mean(-1, keepdim=True)
    elif method != "streamlined":
        raise ValueError(f"unknown RMSNorm method {method!r}, expected one of {RMSNORM_METHODS}")
    inv_r2 = 1.0 / (ms + eps)
    w = weight.to(x.mean.dtype)
    return ParamPair((m * torch.rsqrt(ms + eps)).to(x.mean.dtype) * w,
        (v * inv_r2 * weight.float() ** 2).to(x.var.dtype))


class BatchNormCVP(nn.BatchNorm2d):
    """BatchNorm2d with variance propagation.

    At inference time BatchNorm is a deterministic channel-wise affine transform:
        x_norm = (x - running_mean) / sqrt(running_var + eps)
        y      = weight * x_norm + bias

    The running statistics are fixed constants, so variance propagates trivially.
    Weight and bias may carry IVON posterior variance (weight_var, bias_var).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_var = nn.Parameter(torch.zeros_like(self.weight))
        self.bias_var   = nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, x: ParamPair) -> ParamPair:
        assert not self.training, "BatchNormCVP variance propagation requires eval mode"

        if config.mean_forward_mode:
            return ParamPair.from_mean(F.batch_norm(
                x.mean, self.running_mean, self.running_var,
                self.weight, self.bias, False, 0.0, self.eps,
            ))

        # running_var and running_mean are fixed constants at inference time
        inv_std = (self.running_var + self.eps).rsqrt()          # [C]
        inv_std2 = inv_std ** 2

        # reshape for broadcast over [B, C, H, W]
        rm  = self.running_mean.view(1, -1, 1, 1)
        iv  = inv_std.view(1, -1, 1, 1)
        iv2 = inv_std2.view(1, -1, 1, 1)
        g   = self.weight.view(1, -1, 1, 1)
        gv  = self.weight_var.view(1, -1, 1, 1)
        b   = self.bias.view(1, -1, 1, 1)
        bv  = self.bias_var.view(1, -1, 1, 1)

        mean_norm = (x.mean - rm) * iv
        var_norm  = x.var * iv2

        mean_out = g * mean_norm + b
        # Var[gamma * x_norm + beta] where gamma, x_norm, beta mutually independent:
        # = (E[gamma]^2 + Var[gamma]) * Var[x_norm] + E[x_norm]^2 * Var[gamma] + Var[beta]
        var_out  = (g ** 2 + gv) * var_norm + mean_norm ** 2 * gv + bv

        return ParamPair(mean_out, var_out)


class FilterResponseNormCVP(MapMixin, nn.Module):
    """Filter Response Normalization with variance propagation.

    FRN (Singh & Krishnan, 2020):
        nu2    = mean(x^2, over H×W)          # per (batch, channel)
        x_norm = x / sqrt(nu2 + eps)
        y      = gamma * x_norm + beta

    Two modes, selected by maps.layernorm_method (reusing the same enum):
        STREAMLINED: nu2 estimated from mean only → scale is deterministic
        MF:          nu2 estimated as E[x^2] = mu^2 + var → first-order delta method
    """
    MAP_KIND = "norm"

    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        par_shape = (1, num_features, 1, 1)
        self.gamma     = nn.Parameter(torch.ones(par_shape))
        self.gamma_var = nn.Parameter(torch.zeros(par_shape))
        self.beta      = nn.Parameter(torch.zeros(par_shape))
        self.beta_var  = nn.Parameter(torch.zeros(par_shape))

    @classmethod
    def from_frn(cls, frn: nn.Module) -> "FilterResponseNormCVP":
        obj = cls(num_features=frn.gamma.shape[1], eps=frn.eps)
        with torch.no_grad():
            obj.gamma.copy_(frn.gamma)
            obj.beta.copy_(frn.beta)
        return obj

    def _affine(self, mean_norm: torch.Tensor, var_norm: torch.Tensor) -> ParamPair:
        """Apply gamma/beta affine transform with variance propagation."""
        mean_out = self.gamma * mean_norm + self.beta
        var_out  = (self.gamma ** 2 + self.gamma_var) * var_norm \
            + mean_norm ** 2 * self.gamma_var \
            + self.beta_var
        return ParamPair(mean_out, var_out)

    def _streamlined_forward(self, x: ParamPair) -> ParamPair:
        # nu2 computed from mean only — scale is a deterministic function of E[x]
        nu2     = x.mean.pow(2).mean(dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
        inv_nu2 = (nu2 + self.eps).reciprocal()
        scale   = inv_nu2.sqrt()
        return self._affine(scale * x.mean, inv_nu2 * x.var)

    def _mf_forward(self, x: ParamPair) -> ParamPair:
        # E[x^2] = mu^2 + var, so E[nu2] = mean(mu^2 + var, H×W)
        e_nu2   = (x.mean.pow(2) + x.var).mean(dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
        inv_nu2 = (e_nu2 + self.eps).reciprocal()
        scale   = inv_nu2.sqrt()
        return self._affine(scale * x.mean, inv_nu2 * x.var)

    def _sampling_forward(self, x: ParamPair) -> ParamPair:
        def frn(p, v):
            nu2 = v.pow(2).mean(dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
            return p["gamma"] * v / (nu2 + self.eps).sqrt() + p["beta"]
        params = {"gamma": ParamPair(self.gamma, self.gamma_var), "beta": ParamPair(self.beta, self.beta_var)}
        return sampled_moments(frn, (x,), params, self.maps.layernorm_samples)

    def forward(self, x: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            nu2 = x.mean.pow(2).mean(dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
            norm = x.mean / (nu2 + self.eps).sqrt()
            return ParamPair.from_mean(self.gamma * norm + self.beta)

        match self.maps.layernorm_method:
            case LayerNormMethod.STREAMLINED:
                return self._streamlined_forward(x)
            case LayerNormMethod.MF:
                return self._mf_forward(x)
            case LayerNormMethod.SAMPLING:
                return self._sampling_forward(x)
            case LayerNormMethod.MEAN:
                nu2  = x.mean.pow(2).mean(dim=(2, 3), keepdim=True)
                norm = x.mean / (nu2 + self.eps).sqrt()
                return ParamPair(self.gamma * norm + self.beta, torch.zeros_like(x.var))
            case _:
                return self._mf_forward(x)


