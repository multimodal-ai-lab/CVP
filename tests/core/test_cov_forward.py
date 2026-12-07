"""The linear CLS full-covariance rule (`covariance.LinearCovMixin`), checked against Monte Carlo.

The cov_forward mixins are not attached to the layer classes: they are called unbound
(`LinearCovMixin.cov_forward(layer, pair)`). Two regimes, because the rule adds two independent pieces:
    deterministic weights   isolates the input-uncertainty term (Sigma -> W Sigma W^T)
    random weights          adds the weight-noise diagonal
"""
import pytest
import torch

from cvp.models.cvp.covariance import CovPair, LinearCovMixin
from cvp.models.cvp.linear import LinearLayerCVP

D, B, T, DRAWS = 16, 4, 3, 400_000
# MC noise floor on a mean estimated from DRAWS samples, in relative terms
MC_TOL = 5e-3


def _rand_cov(d: int, scale: float, seed: int = 0) -> torch.Tensor:
    """A PSD covariance with off-diagonal structure (the point of the test)."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(B, d, d, generator=g, dtype=torch.float64)
    return scale * (a @ a.transpose(1, 2) / d + 0.05 * torch.eye(d, dtype=torch.float64))


def _mc_moments(fn, mean: torch.Tensor, cov: torch.Tensor, draws: int = DRAWS):
    """Sample the CLS row from N(mean, cov), push each draw through `fn`, return (mean, cov)."""
    torch.manual_seed(0)
    L = torch.linalg.cholesky(cov)
    eps = torch.randn(draws, B, cov.shape[-1], 1, dtype=torch.float64)
    x = mean[None] + (L[None] @ eps).squeeze(-1)          # [draws, B, D]
    y = fn(x.reshape(-1, cov.shape[-1])).reshape(draws, B, -1)
    mu = y.mean(0)
    dev = y - mu
    return mu, torch.einsum("nbi,nbj->bij", dev, dev) / (draws - 1)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _cls_pair(mean_cls: torch.Tensor, cov: torch.Tensor) -> CovPair:
    """A CovPair whose CLS row carries `cov`; the other tokens are deterministic."""
    mean = torch.zeros(B, T, cov.shape[-1], dtype=torch.float64)
    mean[:, 0] = mean_cls
    return CovPair(mean=mean, cov=cov)


@pytest.fixture(autouse=True)
def _double_precision():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def test_linear_cov_matches_mc():
    """Sigma_out = W Sigma W^T with deterministic weights — should be exact, not approximate."""
    torch.manual_seed(0)
    layer = LinearLayerCVP(D, D).double()
    with torch.no_grad():
        layer.weight_var.zero_()
        layer.bias_var.zero_()
    mean_cls, cov = torch.randn(B, D, dtype=torch.float64), _rand_cov(D, 0.2)
    out = LinearCovMixin.cov_forward(layer, _cls_pair(mean_cls, cov))
    mu_mc, cov_mc = _mc_moments(lambda x: x @ layer.weight.T + layer.bias, mean_cls, cov)
    assert _rel(out.cls_mean, mu_mc) < MC_TOL      # MC noise floor, not the rule's error
    assert _rel(out.cov, cov_mc) < 5e-3


@pytest.mark.slow
def test_linear_weight_noise_is_the_added_diagonal():
    """With random weights the rule adds diag(w_var @ (diag Sigma + mu^2)); MC must agree."""
    torch.manual_seed(0)
    layer = LinearLayerCVP(D, D).double()
    with torch.no_grad():
        layer.weight_var.copy_(torch.rand(D, D, dtype=torch.float64) * 0.01)
        layer.bias_var.copy_(torch.rand(D, dtype=torch.float64) * 0.01)
    mean_cls, cov = torch.randn(B, D, dtype=torch.float64), _rand_cov(D, 0.2, seed=3)
    out = LinearCovMixin.cov_forward(layer, _cls_pair(mean_cls, cov))

    def fn(x):                                        # weights redrawn per row, as CVP assumes
        w = layer.weight + layer.weight_var.sqrt() * torch.randn(x.shape[0], D, D, dtype=torch.float64)
        b = layer.bias + layer.bias_var.sqrt() * torch.randn(x.shape[0], D, dtype=torch.float64)
        return torch.einsum("noi,ni->no", w, x) + b

    _, cov_mc = _mc_moments(fn, mean_cls, cov, draws=200_000)
    assert _rel(out.cov, cov_mc) < 2e-2


def test_covpair_promotion_keeps_the_diagonal():
    """from_param_pair must place the CLS diagonal variance on the covariance diagonal."""
    from cvp.models.cvp.pair import ParamPair
    mean = torch.randn(B, T, D, dtype=torch.float64)
    var = torch.rand(B, T, D, dtype=torch.float64)
    cp = CovPair.from_param_pair(ParamPair(mean, var))
    assert torch.allclose(torch.diagonal(cp.cov, dim1=1, dim2=2), var[:, 0])
    assert float(cp.cov.sum() - torch.diagonal(cp.cov, dim1=1, dim2=2).sum()) == 0.0
