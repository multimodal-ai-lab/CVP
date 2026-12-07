"""KronSampler: MC weight draws from a KFAC Laplace posterior, with its Kronecker correlations.

The fitted posteriors (ivon-experiments' posteriors/fit_laplace.py --structure kron) store two things:
`posterior_variance`, the exact DIAGONAL of the posterior covariance, and `<stem>_hess.pt`, the eigendecomposed
posterior precision itself.
FlatSampler.from_named_variances on the first draws every weight independently. That is the posterior CVP
propagates, but not the one laplace-torch's own sampled predictive draws from (and tunes the prior precision
under). This module draws from the second.

laplace-torch's KronDecomposed precision (damping off, the fit's setting) has one block per Linear / Conv2d
weight and one per bias, in named_modules order:

    weight W [out, in] (a conv flattened to [out, in * kh * kw]), factors [B, A] with B = Q1 diag(l1) Q1^T
    (out x out) and A = Q2 diag(l2) Q2^T (in x in):  P = (Q1 (x) Q2) diag(l1 l2^T + delta) (Q1 (x) Q2)^T
    bias b [out], one factor B:                       P = Q1 diag(l1 + delta) Q1^T

over the row-major vec(W). One draw is therefore

    W = W_MAP + Q1 [E / sqrt(l1 l2^T + delta)] Q2^T,     E ~ N(0, 1) of shape [out, in]
    b = b_MAP + Q1 (e / sqrt(l1 + delta)),               e ~ N(0, 1) of shape [out]

the Kronecker analogue of experiments/uci/la_uci.py's full-covariance draw theta_MAP + U eps / sqrt(lam + p). The
eigenvalues in the file already carry laplace-torch's H factor and `deltas` the prior precision, so the file alone
defines the posterior. KronSampler.from_hess checks that: the diagonal it implies must equal the stored
`posterior_variance` (exact up to float error), which also pins the name mapping and the factor orientation.

KronSampler subclasses FlatSampler and keeps its buffer layout, so every caller of `model._flat_sampler` works
unchanged: draw(), sample()/restore(), set_alpha(), and the shard skip `_noise.normal_()` (a draw consumes exactly
one normal_() over the flat buffer; the rotation consumes no random numbers).

Noise (`rng`, FlatSampler's): "torch" (default) normal_() from torch's generator of the device; "counter"
cvp.sampling.counter_rng after seed(s): the E of draw k is counter_rng.normal(numel, s, k * numel,
stream=STREAMS["flat_sampler"]), element i a pure function of (s, stream, k * numel + i), so the draws are the same
on every device and under any chunking (the rotation and scaling are deterministic arithmetic on E). The shard skip
`_noise.normal_()` applies to rng "torch" only; a counter-mode shard calls seed() with its own key instead.
"""
from pathlib import Path

import torch
from torch import nn

from cvp.sampling import FlatSampler

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

DIAG_RTOL = 1e-3            # max relative |diag implied by the eigenfactors - stored posterior_variance|; the two
                            # are the same float32 computation, so 1e-5 is typical and 1e-3 already means a bug

# ══════════════════════════════════════════════════════════════════════════════


class KronSampler(FlatSampler):
    """FlatSampler whose noise is the KFAC posterior's: N(0, P^-1) per Kronecker block instead of sigma * N(0, 1)."""

    def __init__(self, params: list[nn.Parameter], blocks: list[tuple], device: torch.device,
            rng: str = "torch") -> None:
        """params: the sampled parameters in block order; blocks: per parameter (Q1, Q2 or None, inv_sqrt) on device,
        inv_sqrt [out, in] for a weight block and [out] for a bias block; rng: "torch" / "counter" (module
        docstring)."""
        n = sum(p.numel() for p in params)
        # sigma is FlatSampler's diagonal and is not used here; ones keep its constructor checks meaningful
        super().__init__(params, torch.ones(n), device, params[0].dtype, rng)
        self.alpha = 1.0
        self._blocks, off = [], 0
        for p, (q1, q2, inv_sqrt) in zip(params, blocks):
            self._blocks.append((off, p.numel(), q1, q2, inv_sqrt))
            off += p.numel()

    @classmethod
    def from_hess(cls, model: nn.Module, hess_path: str | Path, rename, device: torch.device,
            variances: dict[str, torch.Tensor], rng: str = "torch") -> "KronSampler":
        """Bind the eigendecomposed KFAC precision in hess_path to model's parameters.

        rename maps a stored name (the fit's wrapped model, e.g. "net.vit.encoder...") to the model's parameter
        name. variances: {name: marginal variance} as the model carries it (variances_from_var_params); the sampled
        set must be exactly its non-zero entries, and the implied diagonal must match them to DIAG_RTOL.
        """
        h = torch.load(hess_path, map_location="cpu", weights_only=False, mmap=True)
        names = [rename(n) for n in h["param_names"]]
        if not (len(names) == len(h["eigenvalues"]) == len(h["eigenvectors"]) == len(h["deltas"])):
            raise SystemExit(f"{hess_path}: {len(names)} names, {len(h['eigenvalues'])} eigenvalue blocks, "
                f"{len(h['eigenvectors'])} eigenvector blocks, {len(h['deltas'])} deltas — not one block per parameter")
        named = dict(model.named_parameters())
        unknown = [n for n in names if n not in named]
        if unknown:
            raise SystemExit(f"{len(unknown)} KFAC blocks name no model parameter, e.g. {unknown[:3]}")
        stochastic = {n for n, v in variances.items() if bool((v != 0).any())}
        if set(names) != stochastic:
            raise SystemExit(f"KFAC blocks ({len(names)}) and the model's non-zero variances ({len(stochastic)}) cover "
                f"different parameters: only KFAC {sorted(set(names) - stochastic)[:3]}, only variances "
                f"{sorted(stochastic - set(names))[:3]}")
        params, blocks, worst = [], [], 0.0
        for name, ls, qs, delta in zip(names, h["eigenvalues"], h["eigenvectors"], h["deltas"]):
            p = named[name]
            delta = delta.to(device, torch.float32)
            if len(ls) == 2:
                q1, q2 = (q.to(device, torch.float32) for q in qs)
                lam = torch.outer(ls[0].to(device, torch.float32), ls[1].to(device, torch.float32)) + delta
                if lam.numel() != p.numel() or lam.shape[0] != p.shape[0]:
                    raise SystemExit(f"{name}: KFAC block {tuple(lam.shape)} does not flatten {tuple(p.shape)} row-major")
                diag = (q1 * q1) @ lam.reciprocal() @ (q2 * q2).T
            elif len(ls) == 1:
                q1, q2 = qs[0].to(device, torch.float32), None
                lam = ls[0].to(device, torch.float32) + delta
                if lam.numel() != p.numel():
                    raise SystemExit(f"{name}: one-factor block of {lam.numel()} for a parameter of {p.numel()}")
                diag = (q1 * q1) @ lam.reciprocal()
            else:
                raise SystemExit(f"{name}: {len(ls)} Kronecker factors")
            if not bool((lam > 0).all()):
                raise SystemExit(f"{name}: non-positive posterior precision eigenvalue {lam.min().item():.3g}")
            ref = variances[name].to(device, torch.float32).reshape(diag.shape)
            worst = max(worst, ((diag - ref).abs() / ref.abs().clamp_min(1e-30)).max().item())
            params.append(p)
            blocks.append((q1, q2, lam.rsqrt()))
        if worst > DIAG_RTOL:
            raise SystemExit(f"{hess_path}: the eigenfactors' diagonal differs from the stored posterior variance by "
                f"{worst:.2e} (> {DIAG_RTOL:g}) — wrong names, orientation or prior")
        sampler = cls(params, blocks, device, rng)
        sampler.names = names               # block order = buffer order (the GLM tangent's keys)
        print(f"KronSampler({Path(hess_path).name}): {sampler.summary()}; eigenfactor diagonal == stored posterior "
            f"variance to {worst:.1e}", flush=True)
        return sampler

    def _fill_noise(self) -> None:
        """One posterior noise draw into the flat noise buffer: N(0, 1) (rng), then each block rotated and scaled."""
        self._normal_noise()
        for off, n, q1, q2, inv_sqrt in self._blocks:
            e = self._noise[off:off + n]
            if q2 is None:
                e.copy_(q1 @ (e * inv_sqrt))
            else:
                E = e.view(inv_sqrt.shape)
                E.copy_(q1 @ (E * inv_sqrt) @ q2.T)
        if self.alpha != 1.0:
            self._noise.mul_(self.alpha)

    def sample(self) -> None:
        self._avg.copy_(self._flat)
        self._fill_noise()
        self._flat.add_(self._noise)

    def noise_views(self) -> list[torch.Tensor]:
        """A fresh posterior noise draw as per-parameter views (the GLM tangent), weights untouched."""
        self._fill_noise()
        return [self._noise[off:off + n] for off, n, *_ in self._blocks]

    def set_alpha(self, alpha: float) -> None:
        """Temper the posterior: noise * alpha (== covariance * alpha**2)."""
        self.alpha = float(alpha)

    def summary(self) -> str:
        n2 = sum(1 for b in self._blocks if b[3] is not None)
        return (f"{len(self._blocks)} tensors ({n2} two-factor, {len(self._blocks) - n2} one-factor), "
            f"{self._noise.numel():,} numel")
