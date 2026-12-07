"""FlatSampler: the one MC weight-sampling implementation.

One flat, pointer-stable buffer holds every sampled parameter, so torch.compile and cudagraph guards pass.
A draw costs four GPU ops, and a restore costs one copy.

- `FlatSampler.from_optimizer`: sigma from a live IVON optimizer.
- `FlatSampler.from_named_variances`: sigma from a per-parameter variance dict.
- `variances_from_var_params`: the variance dict of a CVP model's `*_var` parameters.

Usage: `s = FlatSampler.from_optimizer(opt, dev)`, then `s.sample()` before and `s.restore()` after each forward.
"""

from contextlib import contextmanager

import torch
from torch import nn

from cvp.sampling import counter_rng


class FlatSampler:
    """Draw weight samples into a flat buffer that the parameters view.

    Construct it AFTER the final weights are loaded and BEFORE ``torch.compile``. The caller keeps
    ``torch.compiler.cudagraph_mark_step_begin()`` before each forward and clones the outputs.
    ``set_alpha(a)`` tempers the posterior (sigma * a, i.e. variance * a**2).

    The noise source ``rng`` is "torch" (default) or "counter":

    - "torch": ``normal_()`` from the device's global generator, seeded by the caller; its CUDA numbers
        depend on the GPU type.
    - "counter": ``cvp.sampling.counter_rng``, bit-identical on every device. ``seed(s)`` sets the key and
        restarts the draw count. Draw k after it is ``counter_rng.normal(numel, s, k * numel,
        stream=STREAMS["flat_sampler"])``, so it depends only on (s, k).

    Raises ValueError for an unknown rng, a sigma of the wrong size, no parameters or an all-zero sigma.
    """
    def __init__(self, params: list[nn.Parameter], sigma: torch.Tensor,
            device: torch.device, dtype: torch.dtype, rng: str = "torch") -> None:
        if rng not in ("torch", "counter"):
            raise ValueError(f"rng {rng!r}: 'torch' or 'counter'")
        total_numel = sum(p.numel() for p in params)
        if sigma.numel() != total_numel:
            raise ValueError(
                f"sigma has {sigma.numel()} elements but params hold {total_numel}")
        if not params:
            raise ValueError("no parameters to sample")
        if not (sigma > 0).any():
            raise ValueError(
                "every sigma element is zero — sampling would be a no-op "
                "(variances not loaded, or wrong names?)")

        self._n_params = len(params)
        self.rng, self._seed, self._draws = rng, None, 0
        self._flat = torch.empty(total_numel, device=device, dtype=dtype)
        self._avg = torch.empty(total_numel, device=device, dtype=dtype)
        self._noise = torch.empty(total_numel, device=device, dtype=dtype)
        self.sigma = sigma.to(device=device, dtype=dtype)
        self.base_sigma = self.sigma.clone()

        offset = 0
        for p in params:
            n = p.numel()
            self._flat[offset:offset + n].copy_(p.data.flatten())
            p.data = self._flat[offset:offset + n].view(p.shape)
            offset += n

    @classmethod
    def from_optimizer(cls, optimizer, device: torch.device, rng: str = "torch") -> "FlatSampler":
        """Sigma from a live IVON optimizer's param_groups, in group order.

        Sigma is ``1/sqrt(ess * (hess + weight_decay))`` per param group. The sampler reads ``hess`` as it is
        and never changes it; an ``inf`` entry gives sigma 0 (a deterministic weight).
        """
        params = [p for pg in optimizer.param_groups for p in pg["params"]
            if p is not None]
        dtype = params[0].dtype
        sigma = torch.cat([
            (pg["ess"] * (pg["hess"].to(device) + pg["weight_decay"])).rsqrt_()
            for pg in optimizer.param_groups
        ])
        sampler = cls(params, sigma, device, dtype, rng)
        print(f"FlatSampler(from_optimizer): {sampler.summary()}", flush=True)
        return sampler

    @classmethod
    def from_named_variances(cls, model: nn.Module, variances: dict[str, torch.Tensor],
            device: torch.device, rng: str = "torch") -> "FlatSampler":
        """Bind a per-parameter variance dict to model params by exact name.

        Only dict-covered params enter the buffer; the rest stay deterministic
        and untouched. Unknown keys and shape mismatches raise.
        """
        named = dict(model.named_parameters())
        unknown = variances.keys() - named.keys()
        if unknown:
            raise KeyError(f"variances for unknown params: {sorted(unknown)}")

        params, sigmas = [], []
        for name, p in named.items():
            if name not in variances:
                continue
            var = variances[name]
            if var.shape != p.shape:
                raise ValueError(
                    f"{name}: variance shape {tuple(var.shape)} != param shape "
                    f"{tuple(p.shape)}")
            params.append(p)
            sigmas.append(var.to(device=device, dtype=p.dtype)
                .clamp(min=0).sqrt().flatten())
        if not params:
            raise ValueError("empty variance dict — nothing to sample")
        sampler = cls(params, torch.cat(sigmas), device, params[0].dtype, rng)
        model_numel = sum(p.numel() for p in named.values())
        print(f"FlatSampler(from_named_variances): {sampler.summary()} "
            f"of {len(named)} model params ({model_numel:,} numel)", flush=True)
        return sampler

    def seed(self, seed: int) -> None:
        """rng "counter": the key of the draws that follow, the draw count restarted at 0."""
        if self.rng != "counter":
            raise RuntimeError("seed() is for rng='counter'; rng='torch' is seeded by torch.manual_seed")
        self._seed, self._draws = seed, 0

    def _normal_noise(self) -> None:
        """N(0, 1) into the flat noise buffer: torch's generator, or counter draw k after seed() (KronSampler too)."""
        if self.rng == "torch":
            self._noise.normal_()
            return
        if self._seed is None:
            raise RuntimeError("rng='counter': call seed() before the first draw")
        counter_rng.normal(self._noise.shape, self._seed, self._draws * self._noise.numel(),
            stream=counter_rng.STREAMS["flat_sampler"], out=self._noise)
        self._draws += 1

    def sample(self) -> None:
        """Draw one weight sample into the stable buffer (pointer-stable)."""
        self._avg.copy_(self._flat)
        self._normal_noise()
        self._noise.mul_(self.sigma)
        self._flat.add_(self._noise)

    def restore(self) -> None:
        """Restore the parameter means (bitwise-exact)."""
        self._flat.copy_(self._avg)

    @contextmanager
    def draw(self):
        self.sample()
        try:
            yield
        finally:
            self.restore()

    def set_alpha(self, alpha: float) -> None:
        """Temper the posterior: sigma <- base_sigma * alpha (== var * alpha**2)."""
        self.sigma.copy_(self.base_sigma * alpha)

    def summary(self) -> str:
        """One-line coverage report: bound tensors, numel, nonzero-sigma fraction."""
        nonzero = int((self.base_sigma > 0).sum())
        return (f"{self._n_params} tensors, {self.sigma.numel():,} numel, "
            f"sigma>0 on {nonzero:,} ({100.0 * nonzero / self.sigma.numel():.1f}%)")


def variances_from_var_params(model: nn.Module,
                              zero_after: bool = True) -> dict[str, torch.Tensor]:
    """Harvest ``{mean_param_name: variance}`` from a model's ``*_var`` params.

    With ``zero_after`` the ``*_var`` params are zeroed in place; combined with
    ``mean_forward_mode`` every layer runs an exact mean forward and all
    sampling noise comes from the FlatSampler.
    """
    variances = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.endswith("_var"):
                continue
            variances[name[:-len("_var")]] = p.detach().clone()
            if zero_after:
                p.zero_()
    return variances
