"""FlatSampler: sigma correctness, pointer stability, tempering, analytic moments."""

import ivon
import pytest
import torch
from torch import nn

from cvp.models.cvp.config import config as cvp_config
from cvp.models.cvp.linear import LinearLayerCVP
from cvp.models.cvp.pair import ParamPair
from cvp.sampling import FlatSampler, variances_from_var_params

DEVICE = torch.device("cpu")


def _toy_ivon() -> tuple[nn.Linear, ivon.IVON]:
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    optimizer = ivon.IVON(model.parameters(), lr=0.1, ess=100.0, hess_init=2.0,
        weight_decay=0.01)
    return model, optimizer


class TestFromOptimizer:
    def test_sigma_matches_ivon_formula(self):
        _, optimizer = _toy_ivon()
        pg = optimizer.param_groups[0]
        expected = 1.0 / (pg["ess"] * (pg["hess"] + pg["weight_decay"])).sqrt()
        sampler = FlatSampler.from_optimizer(optimizer, DEVICE)
        assert torch.allclose(sampler.sigma, expected)

    def test_inf_hess_gives_zero_sigma_and_frozen_param(self):
        model, optimizer = _toy_ivon()
        pg = optimizer.param_groups[0]
        pg["hess"][0] = float("inf")
        sampler = FlatSampler.from_optimizer(optimizer, DEVICE)
        assert sampler.sigma[0] == 0.0
        before = model.weight.flatten()[0].item()
        sampler.sample()
        assert model.weight.flatten()[0].item() == before

    def test_hess_is_not_mutated(self):
        _, optimizer = _toy_ivon()
        hess_before = optimizer.param_groups[0]["hess"].clone()
        FlatSampler.from_optimizer(optimizer, DEVICE)
        assert torch.equal(optimizer.param_groups[0]["hess"], hess_before)


class TestBufferSemantics:
    def test_pointer_stability_and_exact_restore(self):
        model, optimizer = _toy_ivon()
        means = {n: p.detach().clone() for n, p in model.named_parameters()}
        sampler = FlatSampler.from_optimizer(optimizer, DEVICE)
        ptrs = {n: p.data.data_ptr() for n, p in model.named_parameters()}
        for _ in range(3):
            sampler.sample()
            assert {n: p.data.data_ptr() for n, p in model.named_parameters()} == ptrs
            sampler.restore()
            assert {n: p.data.data_ptr() for n, p in model.named_parameters()} == ptrs
        for n, p in model.named_parameters():
            assert torch.equal(p.data, means[n])

    def test_draw_restores_on_exception(self):
        model, optimizer = _toy_ivon()
        means = {n: p.detach().clone() for n, p in model.named_parameters()}
        sampler = FlatSampler.from_optimizer(optimizer, DEVICE)
        with pytest.raises(RuntimeError), sampler.draw():
            raise RuntimeError("boom")
        for n, p in model.named_parameters():
            assert torch.equal(p.data, means[n])

    def test_set_alpha(self):
        _, optimizer = _toy_ivon()
        sampler = FlatSampler.from_optimizer(optimizer, DEVICE)
        base = sampler.base_sigma.clone()
        sampler.set_alpha(0.25)
        assert torch.allclose(sampler.sigma, (0.25 ** 2 * base ** 2).sqrt())
        sampler.set_alpha(1.0)
        assert torch.equal(sampler.sigma, base)


class TestFromNamedVariances:
    def test_unknown_key_raises(self):
        model = nn.Linear(4, 3)
        with pytest.raises(KeyError):
            FlatSampler.from_named_variances(model,
                {"nonexistent": torch.ones(3, 4)}, DEVICE)

    def test_shape_mismatch_raises(self):
        model = nn.Linear(4, 3)
        with pytest.raises(ValueError):
            FlatSampler.from_named_variances(model,
                {"weight": torch.ones(2, 2)}, DEVICE)

    def test_uncovered_param_stays_untouched(self):
        model = nn.Linear(4, 3)
        bias_before = model.bias.detach().clone()
        bias_ptr = model.bias.data.data_ptr()
        sampler = FlatSampler.from_named_variances(model,
            {"weight": torch.full((3, 4), 0.5)}, DEVICE)
        sampler.sample()
        assert model.bias.data.data_ptr() == bias_ptr
        assert torch.equal(model.bias.data, bias_before)
        assert not torch.equal(model.weight.data,
            sampler._avg.view(3, 4))
        sampler.restore()

    def test_all_zero_variances_raise(self):
        model = nn.Linear(4, 3)
        with pytest.raises(ValueError, match="no-op"):
            FlatSampler.from_named_variances(model,
                {"weight": torch.zeros(3, 4)}, DEVICE)

    def test_summary_counts(self):
        model = nn.Linear(4, 3)
        var = torch.full((3, 4), 0.5)
        var[0, 0] = 0.0
        sampler = FlatSampler.from_named_variances(model, {"weight": var}, DEVICE)
        assert sampler.summary() == "1 tensors, 12 numel, sigma>0 on 11 (91.7%)"

    def test_harvest_zeroes_var_params(self):
        layer = LinearLayerCVP(4, 3)
        with torch.no_grad():
            layer.weight_var.fill_(0.5)
            layer.bias_var.fill_(0.25)
        variances = variances_from_var_params(layer)
        assert torch.all(layer.weight_var == 0)
        assert torch.all(layer.bias_var == 0)
        assert torch.all(variances["weight"] == 0.5)
        assert torch.all(variances["bias"] == 0.25)
        assert set(variances) == {"weight", "bias"}


class TestSamplerMoments:
    """FlatSampler + mean_forward_mode draws against the ANALYTIC output moments
    of one LinearLayerCVP: mean = x W^T + b, var_k = sum_j x_j^2 Var[w_kj] + Var[b_k]
    (independent Gaussian weights). Route 1 was deleted in Phase B; the closed
    form is the reference now."""

    N_DRAWS = 2000

    def _draws(self, layer, x, sampler):
        outs = []
        cvp_config.mean_forward_mode = True
        try:
            for _ in range(self.N_DRAWS):
                with sampler.draw():
                    outs.append(layer(ParamPair.from_mean(x)).mean)
        finally:
            cvp_config.mean_forward_mode = False
        return torch.stack(outs)

    def _layer_and_vars(self):
        layer = LinearLayerCVP(4, 3)
        with torch.no_grad():
            layer.weight_var.uniform_(0.01, 0.2)
            layer.bias_var.uniform_(0.01, 0.1)
        w_var = layer.weight_var.detach().clone()
        b_var = layer.bias_var.detach().clone()
        return layer, w_var, b_var

    def test_draws_match_analytic_moments(self):
        torch.manual_seed(0)
        x = torch.randn(8, 4)
        layer, w_var, b_var = self._layer_and_vars()

        variances = variances_from_var_params(layer)
        sampler = FlatSampler.from_named_variances(layer, variances, DEVICE)
        torch.manual_seed(1)
        draws = self._draws(layer, x, sampler).detach()

        analytic_mean = torch.nn.functional.linear(x, layer.weight, layer.bias).detach()
        analytic_var = (x ** 2) @ w_var.T + b_var
        sem = (analytic_var / self.N_DRAWS).sqrt()
        assert torch.all((draws.mean(dim=0) - analytic_mean).abs() < 6 * sem)
        var_ratio = draws.var(dim=0) / analytic_var
        assert torch.all(var_ratio > 0.85) and torch.all(var_ratio < 1.15)

    def test_sigma_zero_equals_deterministic_forward(self):
        torch.manual_seed(0)
        x = torch.randn(8, 4)
        layer, _, _ = self._layer_and_vars()
        deterministic = torch.nn.functional.linear(x, layer.weight, layer.bias).detach()

        sampler = FlatSampler.from_named_variances(
            layer, variances_from_var_params(layer), DEVICE)
        sampler.set_alpha(0.0)
        cvp_config.mean_forward_mode = True
        try:
            with sampler.draw():
                out = layer(ParamPair.from_mean(x)).mean.detach()
        finally:
            cvp_config.mean_forward_mode = False
        assert torch.equal(out, deterministic)
