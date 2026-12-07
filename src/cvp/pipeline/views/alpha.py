"""The alpha view: a model under its tempered posterior (every standard deviation x alpha, every variance x alpha^2).

The view is the model's own adapter with four changes, so every step and method of cvp.pipeline.run runs on it:
sampler() calls set_alpha(alpha); build_twin() scales every *_var tensor of the twin by alpha^2; the pool is the fit
split's rows only; and every file lives in <report dir>/alpha<a>/. Its MC-m curve is short: m = 1, 4, 16, 32 from 32
draws. AlphaView is a class mixed in before the adapter's own, so super() reaches the adapter's methods.

    uv run -m cvp.pipeline.run --view alpha:2 --models cifar10_resnet20_ivon --seeds 0 --steps capture fit score \\
        --methods map map_T cvp cvp_k1 streamlining streamlining_k1 --report report
"""
import copy

import numpy as np
import torch
from torch.utils.data import Subset

from cvp.pipeline.adapters.base import Indexed, ModelAdapter
from cvp.pipeline.config import REF_STREAM
from cvp.pipeline.views import View

CURVE = ((1, 4, 16, 32), 32)   # the view's MC-m curve (m values, draws): alpha_sweep's CURVE_M, its last m the draws


@torch.no_grad()
def scale_variances(twin: torch.nn.Module, factor: float) -> None:
    """Every *_var parameter and buffer of the twin x factor, in place."""
    for name, t in [*twin.named_parameters(), *twin.named_buffers()]:
        if name.endswith("_var"):
            t.mul_(factor)


class AlphaView:
    """The view's overrides, mixed in before the adapter's own class (view() builds the instance)."""
    base: ModelAdapter       # the adapter itself: its pool and fit split
    alpha: float
    view: View

    def dir(self):
        return super().dir() / self.view.name

    def teacher_path(self, seed: int):
        return self.own_teacher_path(seed)   # the view's own capture under the tempered posterior

    def sampler(self, post, dev: torch.device, rng: str | None = None):
        s = super().sampler(post, dev, rng)
        s.set_alpha(self.alpha)
        return s

    def build_twin(self, seed: int, dev: torch.device, scales):
        twin = super().build_twin(seed, dev, scales)
        scale_variances(twin, self.alpha * self.alpha)   # alpha_sweep's a2
        return twin

    def pool_rows(self, seed: int) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """(the adapter's fit + holdout rows, sorted; the positions of its fit and holdout rows among them)."""
        fit, hold = self.base.fit_split(seed)
        rows = np.sort(np.concatenate([fit, hold]))
        return rows, (np.searchsorted(rows, fit), np.searchsorted(rows, hold))

    def pool(self, seed: int) -> Indexed:
        return Indexed(Subset(self.base.pool(seed).ds, self.pool_rows(seed)[0].tolist()))

    def fit_split(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        return self.pool_rows(seed)[1]


def view(ad: ModelAdapter, arg: str) -> ModelAdapter:
    """The adapter `ad` under the posterior std x float(arg) (a shallow copy of a class AlphaView + type(ad))."""
    alpha = float(arg)
    v = copy.copy(ad)
    v.__class__ = type(f"Alpha{type(ad).__name__}", (AlphaView, type(ad)), {})
    v.base, v.alpha, v.view = ad, alpha, View(f"alpha{alpha:g}", True, REF_STREAM, CURVE)
    return v
