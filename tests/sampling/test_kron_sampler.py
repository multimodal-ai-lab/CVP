"""KronSampler draws from exactly laplace-torch's KFAC posterior (CPU, a toy two-layer net)."""
from pathlib import Path

import pytest
import torch
from laplace.utils.matrix import Kron
from torch import nn

from cvp.sampling.kron_sampler import KronSampler


def _psd(n: int, g: torch.Generator) -> torch.Tensor:
    x = torch.randn(n, n + 2, generator=g, dtype=torch.float64)
    return x @ x.T / n


def _toy(tmp_path: Path):
    """A net, its hess file in the Laplace fit's format, the matching marginal variances and the dense covariance."""
    g = torch.Generator().manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 4), nn.GELU(), nn.Linear(4, 2))
    kfacs = []
    for lin in (net[0], net[2]):
        b, a = _psd(lin.out_features, g), _psd(lin.in_features, g)
        kfacs += [[b, a], [b]]                     # laplace-torch's curvlinops layout: weight [B, A], bias [B]
    prior = torch.tensor(0.7, dtype=torch.float64)
    post = Kron(kfacs).decompose() + prior         # the posterior precision, as the Laplace fit saves it
    cov = post.to_matrix(exponent=-1)              # dense Sigma over parameters_to_vector order
    names = [f"net.{n}" for n, _ in net.named_parameters()]
    torch.save({"eigenvalues": [[e.float() for e in ls] for ls in post.eigenvalues],
        "eigenvectors": [[q.float() for q in qs] for qs in post.eigenvectors],
        "deltas": [d.float() for d in post.deltas], "param_names": names}, tmp_path / "toy_hess.pt")
    diag, off, variances = cov.diagonal(), 0, {}
    for n, p in net.named_parameters():
        variances[n] = diag[off:off + p.numel()].reshape(p.shape).float()
        off += p.numel()
    return net, tmp_path / "toy_hess.pt", variances, cov


@pytest.mark.slow
def test_draws_have_the_kfac_covariance(tmp_path):
    net, hess, variances, cov = _toy(tmp_path)
    s = KronSampler.from_hess(net, hess, lambda n: n.removeprefix("net."), torch.device("cpu"), variances)
    mean = torch.cat([p.detach().flatten() for p in net.parameters()]).double()
    torch.manual_seed(1)
    draws = []
    for _ in range(40000):
        with s.draw():
            draws.append(torch.cat([p.detach().flatten() for p in net.parameters()]).double())
        # restore is exact: the MAP weights come back bit for bit
    assert torch.equal(torch.cat([p.detach().flatten() for p in net.parameters()]).double(), mean)
    x = torch.stack(draws) - mean
    emp = x.T @ x / len(x)
    scale = cov.diagonal().sqrt()
    corr_err = ((emp - cov) / torch.outer(scale, scale)).abs().max().item()
    assert corr_err < 0.03, corr_err              # MC error of a correlation at n = 40k is ~0.005
    assert (cov - torch.diag(cov.diagonal())).abs().max() > 0.1 * cov.diagonal().min()   # the toy IS correlated


def test_alpha_scales_the_noise(tmp_path):
    net, hess, variances, _ = _toy(tmp_path)
    s = KronSampler.from_hess(net, hess, lambda n: n.removeprefix("net."), torch.device("cpu"), variances)
    torch.manual_seed(2)
    a = torch.cat([v.clone() for v in s.noise_views()])
    s.set_alpha(0.5)
    torch.manual_seed(2)
    b = torch.cat([v.clone() for v in s.noise_views()])
    assert torch.allclose(b, 0.5 * a)


def test_wrong_variances_are_refused(tmp_path):
    net, hess, variances, _ = _toy(tmp_path)
    bad = dict(variances) | {"0.weight": variances["0.weight"] * 1.1}   # not the posterior's diagonal
    with pytest.raises(SystemExit, match="diagonal differs"):
        KronSampler.from_hess(net, hess, lambda n: n.removeprefix("net."), torch.device("cpu"), bad)
    missing = {k: v for k, v in variances.items() if k != "2.bias"} | {"2.bias": torch.zeros(2)}
    with pytest.raises(SystemExit, match="cover different parameters"):
        KronSampler.from_hess(net, hess, lambda n: n.removeprefix("net."), torch.device("cpu"), missing)
