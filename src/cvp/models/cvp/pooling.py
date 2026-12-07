"""The max-pooling moment map: `MaxPool2dCVP` (mean only, gather at the argmax, sampling)."""
import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.config import MapMixin, PoolMethod, config
from cvp.models.cvp.generic import sampled_moments
from cvp.models.cvp.pair import ParamPair


class MaxPool2dCVP(MapMixin, nn.MaxPool2d):
    """MaxPool2d with variance propagation.

    The k×k input pixels in each pooling window are treated as independent
    Gaussians (as in every other moment map).  The output moments are
    estimated by Monte Carlo: draw N realisations of the full feature map,
    pool each one with standard max-pool, then compute empirical mean/var.

    Modes (maps.maxpool_method, a PoolMethod):
        MEAN:      apply max-pool to mean only, output variance = 0
        MEAN_VAR:  pool the mean, gather the input variance at the argmax
        SAMPLING:  MC sampling (N = maps.layernorm_samples)

    mean_forward_mode: MaxPool has no learnable weights, so this falls back
    to MEAN mode.
    """
    MAP_KIND = "pool"

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
        # Never propagate indices: the maps need only values.
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            ceil_mode=ceil_mode,
            return_indices=False,
        )

    @classmethod
    def from_maxpool(cls, pool: nn.MaxPool2d) -> "MaxPool2dCVP":
        return cls(
            kernel_size=pool.kernel_size,
            stride=pool.stride,
            padding=pool.padding,
            dilation=pool.dilation,
            ceil_mode=pool.ceil_mode,
        )

    def _mean_forward(self, x: ParamPair) -> ParamPair:
        mean_out = F.max_pool2d(
            x.mean, self.kernel_size, self.stride, self.padding,
            self.dilation, self.ceil_mode,
        )
        return ParamPair(mean_out, torch.zeros_like(mean_out))

    def _mean_var_forward(self, x: ParamPair) -> ParamPair:
        B, C, _, _ = x.mean.shape
        mean_out, indices = F.max_pool2d(
            x.mean, self.kernel_size, self.stride, self.padding,
            self.dilation, self.ceil_mode, return_indices=True,
        )
        flat_idx = indices.view(B, C, -1)
        var_out  = x.var.view(B, C, -1).gather(2, flat_idx).view_as(mean_out)
        return ParamPair(mean_out, var_out)

    def _sampling_forward(self, x: ParamPair) -> ParamPair:
        pool = lambda p, v: F.max_pool2d(v, self.kernel_size, self.stride, self.padding, self.dilation, self.ceil_mode)
        return sampled_moments(pool, (x,), {}, self.maps.layernorm_samples)

    def forward(self, x: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return self._mean_forward(x)

        match self.maps.maxpool_method:
            case PoolMethod.MEAN:
                return self._mean_forward(x)
            case PoolMethod.MEAN_VAR:
                return self._mean_var_forward(x)
            case PoolMethod.SAMPLING:
                return self._sampling_forward(x)
        raise ValueError(f"Unknown max-pool method: {self.maps.maxpool_method}")
