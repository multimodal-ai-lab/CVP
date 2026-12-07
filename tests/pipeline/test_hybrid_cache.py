"""cvp.pipeline.methods.hybrid_cache on a synthetic head-input cache behind the fake adapter (CPU): resolve picks the
cached method for a head_cache adapter, a fitted method's test predictive is the mean softmax of the head on its points
under the fixed set's explicit LoRA head draws, a joint method at the start scales and the frozen fit's points is the
frozen method, its fit moves the prefix's scales up to the site and no later one, and the score step writes a row of
every study at both sites."""
import dataclasses

import numpy as np
import pytest
import torch
from fake import CPU, FakeAdapter, make_inputs
from torch import nn

from cvp.evaluation import reports
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import capture, cli, score as SC
from cvp.pipeline.config import HYBRID_FIXED_STREAM
from cvp.pipeline.methods import base as B, hybrid as H, hybrid_cache as HC, resolve
from cvp.pipeline.methods.twin import TwinMethod
from cvp.sampling import counter_rng
from cvp.sampling.counter_rng import STREAMS

S, D, R, SITES = 3, 6, 2, (1, 2)   # points, head-input units, LoRA rank, the cached sites (head input, logits)
PAPER_LOG_T = torch.tensor([0.2, -0.1, 0.3])   # the paper CVP fit's scales of HiddenTwin's three sites


class HiddenTwin(nn.Module):
    """adapters/llm.LLMTwin's interface (hidden=True) on the fake inputs: log_T and _mask over three sites, the
    head-input pair after the scales of sites 0 and 1, the logit pair after site 2's."""

    def __init__(self, k: int):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.register_buffer("a", torch.randn(4, D, generator=g))
        self.register_buffer("b", torch.rand(4, D, generator=g))
        self.register_buffer("w", torch.randn(k, D, generator=g))
        self.log_T = nn.Parameter(torch.zeros(3))
        self.register_buffer("_mask", torch.ones(3))

    def forward(self, x):
        t = (2 * self.log_T * self._mask).exp()
        fn = ParamPair(x @ self.a, (x * x) @ self.b * t[0] * t[1])
        return fn, ParamPair(fn.mean @ self.w.T, fn.var @ (self.w ** 2).T * t[2])


class CacheAdapter(FakeAdapter):
    head_cache = True
    score_batch = 8

    def head_cache_path(self, seed):
        return self.root / f"head_inputs_seed{seed}.npz"

    def build_twin(self, seed, dev, scales, hidden=False):
        return HiddenTwin(self.n_classes).to(dev) if hidden else super().build_twin(seed, dev, scales)


@pytest.fixture
def ad(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    a = CacheAdapter(tmp_path / "m")
    a.model, a.m_values = "fake_hybrid_cache", (1, 2, 4, 8, 16)
    (tmp_path / "m").mkdir()
    monkeypatch.setitem(reports.REPORT_DIRS, a.model, str(tmp_path / "m"))
    make_inputs(a)
    rep = reports.load(a.model, 0)
    rep["methods"]["streamlining"] = {"flops_rel": 1.5}
    rep["paper_methods"]["streamlining"] = "streamlining"
    reports.write(a.model, 0, rep | {"flops": {"flops_per_prompt": {"map": 1e3}}})
    g, n, k = torch.Generator().manual_seed(5), a.n, a.n_classes
    r = lambda *s: torch.randn(*s, generator=g).numpy()
    z = {"head_w": r(k, D), "head_a_mean": r(R, D), "head_a_var": 0.1 * np.abs(r(R, D)), "head_b": r(k, R),
        "head_scaling": 2.0, "sites": np.array(SITES), "site_names": np.array(["t_fn", "t_logit"]),
        "map_unit_var_fn": np.abs(r(D)), "map_unit_var_logit": np.abs(r(k))}
    for split in ("pool", "test"):
        for prefix in ("cvp", "sl", "map"):
            for site, d in (("fn", D), ("logit", k)):
                z[f"{split}_{prefix}_{site}_mean"] = r(n, d)
                if prefix != "map":
                    z[f"{split}_{prefix}_{site}_var"] = np.abs(r(n, d))
    np.savez(a.head_cache_path(0), **z)
    return a


@pytest.fixture
def jad(ad):
    """ad with a paper CVP fit and the cache's cvp / sl arrays from HiddenTwin (its paper scales / T = 1), as
    adapters/llm.head_inputs writes them."""
    cli.save_pt(B.fit_path(ad, 0, "cvp"), {"state": {"log_T": PAPER_LOG_T.clone()}})
    z = dict(np.load(ad.head_cache_path(0)))
    twin = HiddenTwin(ad.n_classes)
    with torch.no_grad():
        for prefix, log_t in (("cvp", PAPER_LOG_T), ("sl", torch.zeros(3))):
            twin.log_T.copy_(log_t)
            for site, pair in zip(("fn", "logit"), twin(ad.x)):
                for split in ("pool", "test"):
                    z[f"{split}_{prefix}_{site}_mean"], z[f"{split}_{prefix}_{site}_var"] = pair.mean.numpy(), \
                        pair.var.numpy()
    np.savez(ad.head_cache_path(0), **z)
    return ad


def _ctx(ad):
    z = np.load(ad.testref_path(0))
    ctx = B.Context(ad, 0, CPU, torch.as_tensor(z["map_probs"]), z["question_id"], z["labels"])
    ctx.ed_points = SC.Scoring(ad, 0, CPU, z).ed_points
    return ctx


def _one_epoch(monkeypatch):
    monkeypatch.setattr(TwinMethod, "cfg", lambda self, *a, **k: dataclasses.replace(B.Method.cfg(self, *a, **k),
        n_epochs=1))


def test_resolve_picks_the_cached_method(ad):
    for name in (f"h_cvp2mc_at{SITES[0]}_S{S}_c0_frozen", f"h_cvp2mc_at{SITES[0]}_S{S}_c0"):
        assert type(resolve([name], ad)[0]) is HC.HeadCacheHybrid
        assert type(resolve([name], FakeAdapter(ad.root))[0]) is H.HybridMethod
    with pytest.raises(ValueError):
        HC.HeadCacheHybrid(f"h_cvp2mc_at{SITES[0]}_S{S}_b0")   # fixed points without a fit: not cached
    assert HC.HeadCacheHybrid(f"h_cvp2mc_at{SITES[0]}_S{S}_c0_frozen_elr0.03").lr == 0.03


@pytest.mark.slow
def test_predict_is_the_mean_over_points_and_head_draws(ad, monkeypatch):
    _one_epoch(monkeypatch)
    m = resolve([f"h_cvp2mc_at{SITES[0]}_S{S}_c0_frozen"], ad)[0]
    fit = m.fit(ad, 0, CPU)
    q = m.predict(ad, 0, fit, _ctx(ad))[m.name].q
    c = np.load(ad.head_cache_path(0))
    t = {k: torch.as_tensor(c[k]) for k in c.files if k.startswith(("head_", "test_cvp_fn"))}
    x = t["test_cvp_fn_mean"] + t["test_cvp_fn_var"].sqrt() * fit["state"]["eps"][:, None]   # [S, N, D]
    probs = []
    for k in range(S):
        a = t["head_a_mean"] + t["head_a_var"].sqrt() * counter_rng.normal((R, D), H.key(HYBRID_FIXED_STREAM, k),
            stream=STREAMS["flat_sampler"])
        probs.append(torch.softmax(x[k] @ t["head_w"].T + 2.0 * (x[k] @ a.T) @ t["head_b"].T, -1))
    torch.testing.assert_close(q, torch.stack(probs).mean(0), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("study", ["cvp2mc", "sl2mc"])
def test_joint_at_its_start_is_the_frozen_method(jad, monkeypatch, study):
    _one_epoch(monkeypatch)
    for i in SITES:
        frozen, joint = resolve([f"h_{study}_at{i}_S{S}_c0_frozen", f"h_{study}_at{i}_S{S}_c0"], jad)
        fit = frozen.fit(jad, 0, CPU)
        start = fit | {"state": {"scales": joint.parts(jad, 0, CPU).paper, "eps": fit["state"]["eps"]}}
        torch.testing.assert_close(joint.predict(jad, 0, start, _ctx(jad))[joint.name].q,
            frozen.predict(jad, 0, fit, _ctx(jad))[frozen.name].q, rtol=1e-6, atol=1e-7)


def test_the_joint_fit_moves_the_scales_up_to_its_site(jad, monkeypatch):
    _one_epoch(monkeypatch)
    for i, units in zip(SITES, (D, jad.n_classes)):
        fit = resolve([f"h_cvp2mc_at{i}_S{S}_c0"], jad)[0].fit(jad, 0, CPU)
        new = fit["state"]["scales"]["log_T"]
        assert (new[:i + 1] != PAPER_LOG_T[:i + 1]).all() and torch.equal(new[i + 1:], PAPER_LOG_T[i + 1:])
        assert fit["grid"][fit["lr"]]["n_trainable"] == i + 1 + S * units and fit["state"]["eps"].shape == (S, units)


def test_the_score_step_writes_every_study_at_both_sites(jad, monkeypatch):
    _one_epoch(monkeypatch)
    names = [f"h_{s}_at{i}_S{S}_c0_frozen" for s in ("cvp2mc", "sl2mc", "map2mc") for i in SITES] + [
        f"h_{s}_at{i}_S{S}_c0" for s in ("cvp2mc", "sl2mc") for i in SITES]
    methods = resolve(names, jad)
    for m in methods:
        cli.save_pt(B.fit_path(jad, 0, m.name), m.fit(jad, 0, CPU))
    SC.score(jad, 0, CPU, methods, "hybrid", False)
    rows = reports.load(jad.model, 0, "hybrid")["methods"]
    assert set(names) <= set(rows) and all(rows[n]["ed_draws"] == S for n in names)
    assert all(rows[n]["flops_rel"] > {"cvp2mc": 1.0, "sl2mc": 1.5, "map2mc": 1.0}[n.split("_")[1]] for n in names)
