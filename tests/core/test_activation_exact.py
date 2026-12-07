"""The exact-GELU map must be finite on sane inputs and carry no state through state_dict.

Regression test: as persistent buffers, the Gauss-Legendre nodes of Owen's T integral let a
checkpoint bundle built from a meta-initialised model hand every later model NaN nodes, and the
map returned a non-finite variance on every token. The constants live outside the module's
state and are materialised per device on first use.
"""
import torch
from torch import nn

from cvp.models.cvp.activations import GL_NODES, ActivationFunctionCVP
from cvp.models.cvp.config import ActivationMethod, config
from cvp.models.cvp.pair import ParamPair


def _exact_gelu():
    previous = config.activation_method
    config.activation_method = ActivationMethod.EXACT
    try:
        return ActivationFunctionCVP(nn.GELU())
    finally:
        config.activation_method = previous


def test_exact_gelu_finite_on_a_grid():
    act = _exact_gelu()
    means = torch.linspace(-12.0, 12.0, 97)
    vars_ = torch.logspace(-8, 3, 89)
    m, v = torch.meshgrid(means, vars_, indexing="ij")
    out = act(ParamPair(m.clone(), v.clone()))
    assert torch.isfinite(out.mean).all() and torch.isfinite(out.var).all()
    assert (out.var >= 0).all()


def test_exact_gelu_keeps_no_state():
    act = _exact_gelu()
    assert list(act.state_dict()) == []                      # nothing for load_state_dict to clobber
    assert len(GL_NODES) == 3 and all(isinstance(x, float) for tw in GL_NODES for x in tw)   # module constants
    # a hostile state_dict (what a meta-built harvest model used to hand over) is ignored
    _missing, unexpected = act.load_state_dict({"_gl_t": torch.full((3,), float("nan"))}, strict=False)
    assert "_gl_t" in unexpected
    out = act(ParamPair(torch.zeros(2, 3), torch.ones(2, 3)))
    assert torch.isfinite(out.var).all()
