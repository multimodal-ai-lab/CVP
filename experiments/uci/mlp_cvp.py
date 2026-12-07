"""The ReLU MLP, its IVON posterior, and its CVP (moment-propagating) counterpart with per-channel variance temperatures.

``make_mlp(d, hidden)`` is the plain network IVON trains (Linear / ReLU ... Linear -> 1). ``CVPMLP`` rebuilds it from
LinearLayerCVP + ActivationFunctionCVP(nn.ReLU()) with the IVON posterior variance 1 / (ess (h + delta)) in the
``*_var`` parameters (the same sigma FlatSampler.from_optimizer draws with). ``rule`` picks the activation rule:

    exact   closed-form ReLU moments (CVP)
    delta   first-order Taylor, var * 1[m > 0], mean relu(m) (Streamlining / SUQ)

Per-channel log-temperatures ``tau`` sit on the variance leaving every linear layer (hidden units and the output),
v <- exp(tau) v, zero = the uncalibrated propagation (T = 1).
"""
import torch
from torch import nn

from cvp.models.cvp.activations import ActivationFunctionCVP
from cvp.models.cvp.config import ActivationMethod, config as cvp_config
from cvp.models.cvp.linear import LinearLayerCVP
from cvp.models.cvp.pair import ParamPair

RULES = {"exact": ActivationMethod.EXACT, "delta": ActivationMethod.DELTA}


def make_mlp(d: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers, width = [], d
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 1))


def ivon_variances(net: nn.Module, opt_state: dict) -> list[torch.Tensor]:
    """-> the posterior variance of each parameter of ``net``, in parameters() order, from an IVON state_dict."""
    (pg,) = opt_state["param_groups"]
    var = 1.0 / (pg["ess"] * (pg["hess"] + pg["weight_decay"]))
    out, offset = [], 0
    for p in net.parameters():
        out.append(var[offset:offset + p.numel()].reshape(p.shape).clone())
        offset += p.numel()
    if offset != var.numel():
        raise ValueError(f"IVON state holds {var.numel()} variances, the net {offset} parameters")
    return out


class CVPMLP(nn.Module):
    def __init__(self, net: nn.Sequential, variances: list[torch.Tensor], rule: str):
        super().__init__()
        cvp_config.activation_method = RULES[rule]   # read once, at ActivationFunctionCVP construction
        cvp_config.mean_forward_mode = False
        self.rule = rule
        linears = [m for m in net if isinstance(m, nn.Linear)]
        self.linears = nn.ModuleList()
        var_iter = iter(variances)
        for lin in linears:
            cvp = LinearLayerCVP(lin.in_features, lin.out_features)
            with torch.no_grad():
                cvp.weight.copy_(lin.weight)
                cvp.bias.copy_(lin.bias)
                cvp.weight_var.copy_(next(var_iter))
                cvp.bias_var.copy_(next(var_iter))
            cvp.requires_grad_(False)
            self.linears.append(cvp)
        self.acts = nn.ModuleList(ActivationFunctionCVP(nn.ReLU()) for _ in linears[:-1])
        self.tau = nn.ParameterList(nn.Parameter(torch.zeros(lin.out_features)) for lin in linears)
        self.base_vars = [(l.weight_var.detach().clone(), l.bias_var.detach().clone()) for l in self.linears]

    @torch.no_grad()
    def set_alpha(self, alpha: float) -> None:
        """Temper the weight posterior as FlatSampler.set_alpha does: sigma * alpha, i.e. every *_var * alpha^2."""
        for lin, (w, b) in zip(self.linears, self.base_vars):
            lin.weight_var.copy_(w * alpha ** 2)
            lin.bias_var.copy_(b * alpha ** 2)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        """-> (mu_f, v_f) of shape [B] (and the per-layer pre-activation ParamPairs with ``return_hidden``)."""
        h = ParamPair(x, torch.zeros_like(x))
        hidden = []
        for i, lin in enumerate(self.linears):
            h = lin(h)
            h = ParamPair(h.mean, h.var * self.tau[i].exp())
            hidden.append(h)
            if i < len(self.acts):
                h = self.acts[i](h)
        out = (h.mean[:, 0], h.var[:, 0])
        return (out, hidden) if return_hidden else out
