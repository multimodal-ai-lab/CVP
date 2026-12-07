"""Laplace posteriors of the UCI MAP nets (phase 2): diagonal and full-covariance GGN, one prior precision each.

Same protocol as ivon-experiments' posteriors/fit_laplace.py, written out for an MLP (that fit is bound to the
image models): the GGN is estimated on the TRAINING part, J^T J / sigma^2 with J the per-example Jacobian of f w.r.t.
every parameter (all layers Bayesian, as in Streamlining's regression LA); the prior precision p is tuned ONCE per posterior on
the labelled validation part by the GLM predictive NLPD over P_GRID, and every downstream method inherits that
posterior.

    diag   Sigma = diag(1 / (diag(GGN) + p))
    full   Sigma = (GGN + p I)^-1 via one eigendecomposition GGN = U diag(lam) U^T (so the p grid costs no inversions)

Predictives per posterior: GLM (the linearised network, f ~ N(f_map, J Sigma J^T)), MC through the network
(NN sampling, MC_DRAWS draws: the diagonal one through FlatSampler.from_named_variances, the full one by
theta = theta_map + U eps / sqrt(lam + p), which FlatSampler's diagonal sigma cannot express), and CVP / Streamlining
on the posterior's marginal variances diag(Sigma) (for the full posterior that is its diagonal: the propagation rules
take independent weights).
"""
import math

import numpy as np
import torch
from torch.func import functional_call, jacrev, vmap
from uci_metrics import gauss_nll

from cvp.sampling import FlatSampler

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

P_GRID      = torch.logspace(-4, 4, 33, dtype=torch.float64)   # prior precision grid (GLM validation NLPD)
JAC_CHUNK   = 512                                               # examples per Jacobian chunk

# ══════════════════════════════════════════════════════════════════════════════


def jacobian(net, x: torch.Tensor) -> torch.Tensor:
    """-> [B, P] float64: d f(x_b) / d theta, parameters flattened in net.parameters() order."""
    params = {k: v.detach() for k, v in net.named_parameters()}

    def f(p, xi):
        return functional_call(net, p, (xi[None],))[0, 0]

    out = []
    for c in x.split(JAC_CHUNK):
        jac = vmap(jacrev(f), in_dims=(None, 0))(params, c)
        out.append(torch.cat([jac[k].reshape(c.shape[0], -1) for k in params], 1).double())
    return torch.cat(out)


class LaplaceMLP:
    def __init__(self, net, sigma2: float, x_train: torch.Tensor):
        self.net, self.sigma2 = net, sigma2
        self.theta = torch.cat([p.detach().flatten() for p in net.parameters()]).double()
        J = jacobian(net, x_train)
        ggn = J.T @ J / sigma2
        self.ggn_diag = ggn.diagonal().clone()
        self.lam, self.U = torch.linalg.eigh(ggn)
        self.lam = self.lam.clamp(min=0.0)          # PSD by construction; clamps round-off negatives only
        del ggn
        self.prior = {}

    def marginal_var(self, kind: str) -> torch.Tensor:
        p = self.prior[kind]
        if kind == "diag":
            return 1.0 / (self.ggn_diag + p)
        return (self.U ** 2) @ (1.0 / (self.lam + p))

    def glm_var(self, kind: str, J: torch.Tensor, p: float | None = None) -> torch.Tensor:
        p = self.prior[kind] if p is None else p
        if kind == "diag":
            return (J ** 2) @ (1.0 / (self.ggn_diag + p))
        return ((J @ self.U) ** 2) @ (1.0 / (self.lam + p))

    def tune(self, x_val, y_val) -> dict:
        """Pick p per posterior by the GLM validation NLPD; -> {kind: {p, val_nlpd, grid_edge}}."""
        with torch.no_grad():
            mu = self.net(x_val)[:, 0].double()
        J = jacobian(self.net, x_val)
        info = {}
        for kind in ("diag", "full"):
            nll = [gauss_nll(y_val.double(), mu, self.glm_var(kind, J, float(p)) + self.sigma2).mean().item()
                for p in P_GRID]
            i = int(np.argmin(nll))
            self.prior[kind] = float(P_GRID[i])
            info[kind] = {"prior_precision": self.prior[kind], "val_glm_nlpd": nll[i],
                "grid_edge": i in (0, len(P_GRID) - 1)}
        return info

    def split(self, flat: torch.Tensor) -> list[torch.Tensor]:
        out, o = [], 0
        for p in self.net.parameters():
            out.append(flat[o:o + p.numel()].reshape(p.shape).float())
            o += p.numel()
        return out

    @torch.no_grad()
    def mc_draws(self, kind: str, xs: dict, S: int, seed: int) -> dict:
        """-> {split: [S, B]} NN-sampling draws of f."""
        torch.manual_seed(seed)
        out = {k: torch.empty(S, x.shape[0]) for k, x in xs.items()}
        if kind == "diag":
            names = [n for n, _ in self.net.named_parameters()]
            sampler = FlatSampler.from_named_variances(self.net, dict(zip(names, self.split(self.marginal_var("diag")))),
                torch.device("cpu"))
            for s in range(S):
                with sampler.draw():
                    for k, x in xs.items():
                        out[k][s] = self.net(x)[:, 0]
            return out
        names = [n for n, _ in self.net.named_parameters()]
        scale = 1.0 / (self.lam + self.prior["full"]).sqrt()
        for s in range(S):
            theta = self.theta + self.U @ (torch.randn_like(scale) * scale)
            params = dict(zip(names, self.split(theta)))
            for k, x in xs.items():
                out[k][s] = functional_call(self.net, params, (x,))[:, 0]
        return out


def summary(la: LaplaceMLP) -> dict:
    return {"n_params": int(la.theta.numel()), "sigma": math.sqrt(la.sigma2),
        "ggn_eig_max": float(la.lam.max()), "ggn_eig_median": float(la.lam.median())}
