"""config.activation_chunk: the activation rules evaluated a few inputs of the batch at a time give the same moments."""
import pytest
import torch
from torch import nn

from cvp.models.cvp.activations import TLUCVP, ActivationFunctionCVP
from cvp.models.cvp.config import ActivationMethod, config
from cvp.models.cvp.pair import ParamPair

BATCH = 10


def both(monkeypatch, layer: nn.Module, x: ParamPair, chunk: int) -> tuple[ParamPair, ParamPair]:
    """The layer's output with the whole batch at once and `chunk` inputs at a time."""
    monkeypatch.setattr(config, "activation_chunk", None)
    whole = layer(x)
    monkeypatch.setattr(config, "activation_chunk", chunk)
    return whole, layer(x)


@pytest.mark.parametrize("chunk", [1, 3, BATCH])   # 3 leaves a shorter last chunk
def test_exact_gelu_in_chunks(monkeypatch, chunk):
    monkeypatch.setattr(config, "activation_method", ActivationMethod.EXACT)
    torch.manual_seed(0)
    x = ParamPair(torch.randn(BATCH, 7, 16, dtype=torch.float64), torch.rand(BATCH, 7, 16, dtype=torch.float64) * 3)
    whole, parts = both(monkeypatch, ActivationFunctionCVP(nn.GELU()), x, chunk)
    assert torch.allclose(parts.mean, whole.mean, rtol=1e-12, atol=0)
    assert torch.allclose(parts.var, whole.var, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("method", [ActivationMethod.SHIFT, ActivationMethod.EXACT, ActivationMethod.DELTA])
def test_tlu_in_chunks(monkeypatch, method):
    monkeypatch.setattr(config, "tlu_method", method)
    torch.manual_seed(0)
    tlu = TLUCVP(5).double()
    with torch.no_grad():
        tlu.tau.normal_()
        tlu.tau_var.uniform_(0, 0.1)
    x = ParamPair(torch.randn(BATCH, 5, 4, 4, dtype=torch.float64), torch.rand(BATCH, 5, 4, 4, dtype=torch.float64) * 3)
    whole, parts = both(monkeypatch, tlu, x, 3)
    assert torch.allclose(parts.mean, whole.mean, rtol=1e-12, atol=0)
    assert torch.allclose(parts.var, whole.var, rtol=1e-12, atol=1e-300)


def test_chunks_keep_the_gradient(monkeypatch):
    monkeypatch.setattr(config, "activation_method", ActivationMethod.EXACT)
    monkeypatch.setattr(config, "activation_chunk", 3)
    var = torch.rand(BATCH, 6, dtype=torch.float64, requires_grad=True)
    out = ActivationFunctionCVP(nn.GELU())(ParamPair(torch.randn(BATCH, 6, dtype=torch.float64), var))
    out.var.sum().backward()
    assert var.grad is not None and (var.grad != 0).all()
