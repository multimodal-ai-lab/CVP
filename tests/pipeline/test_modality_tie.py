"""CPU: the tied-modality placement of the VLMs (placement all_sites_tied, convert_hf.VLMTwin.tie_modalities).

A tied twin trains one scale per site for the text and the image tokens: half the dual layout's scales. Its output,
its fit state and its gradient are those of the dual twin with each vis scale set to its lang scale. The method
cvp_all_sites_tied resolves on the VLMs only.
"""
import pytest
import torch
from twin_fixtures import VLM, build, convert

from cvp.evaluation import names
from cvp.pipeline import adapters, convert as V, methods as M, placement as P

TIED = P.PLACEMENTS["all_sites_tied"]
REAL = {"viltvqa": (250, 129), "beitvqa": (274, 141), "beitnlvr2": (273, 140)}   # spec: 12 layers' dual, tied scales


def _twins(kind: str):
    """(dual twin, tied twin, input) of a kind's random-init network under the cvp maps, the dual twin's trained lang
    scales random and each trained vis scale equal to its lang scale, the tied twin's scales the same."""
    adapters.get(VLM[kind]).configure("cvp")
    net, vd, x = build(kind)
    dual = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS["all_sites"])
    tied = V.place_scales(convert(kind, net, vd, x), TIED).tie_modalities()
    g = torch.Generator().manual_seed(4)
    lang = {s.name: torch.randn(1, generator=g) * 0.3 for s in dual.sites() if "vis" not in s.tags}
    with torch.no_grad():
        for twin in (dual, tied):
            for s, m in zip(twin.sites(), twin.positions()):
                if P.picks(TIED, s):
                    m.log_T.copy_(lang[s.name.replace("_vis", "_lang")])
    return dual, tied, x


@pytest.mark.parametrize("kind", list(VLM))
def test_tied_counts_at_full_depth(kind):
    """At the real models' 12 layers: ViLT 250 dual / 129 tied scales, BEiT-3 VQA 274 / 141, NLVR2 273 / 140."""
    sites = P.dual_sites(12, kind)
    dual = sum(P.picks(TIED, s) for s in sites)
    pairs = sum("vis" in s.tags for s in sites)
    assert (dual, dual - pairs) == REAL[kind]


@pytest.mark.parametrize("kind", list(VLM))
def test_tied_twin_halves_the_scales(kind, keep_config):
    dual, tied, _ = _twins(kind)
    pairs = sum("vis" in s.tags for s in tied.sites())
    assert tied.n_temperatures() == dual.n_temperatures() - pairs
    assert tied.n_temperatures() == sum(p.numel() for p in tied.parameters() if p.requires_grad)
    for s, m in zip(tied.sites(), tied.positions()):
        if "vis" in s.tags:
            j = [t.name for t in tied.sites()].index(s.name.replace("_vis", "_lang"))
            assert m.log_T is tied.positions()[j].log_T, s.name


@pytest.mark.parametrize("kind", list(VLM))
def test_tied_twin_is_the_dual_twin_with_equal_scales(kind, keep_config):
    """Output bit for bit, the fit state loaded into a fresh dual twin, and the shared scale's gradient the sum of
    the pair's gradients in the dual twin."""
    dual, tied, x = _twins(kind)
    with torch.no_grad():
        want, got = dual(x), tied(x)
    assert torch.equal(got.mean, want.mean) and torch.equal(got.var, want.var)
    state = tied.vector_state()
    net, vd, _ = build(kind)
    fresh = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS["all_sites"])
    fresh.load_temperatures(state)
    with torch.no_grad():
        out = fresh(x)
    assert torch.equal(out.mean, want.mean) and torch.equal(out.var, want.var)
    for twin in (dual, tied):
        twin(x).var.sum().backward()
    names_ = [s.name for s in dual.sites()]
    for s, m in zip(tied.sites(), tied.positions()):
        if "lang" in s.tags:
            j = names_.index(s.name.replace("_lang", "_vis"))
            want_g = dual.positions()[names_.index(s.name)].log_T.grad + dual.positions()[j].log_T.grad
            assert torch.allclose(m.log_T.grad, want_g, rtol=1e-5, atol=1e-12), s.name


def test_adapter_builds_the_tied_twin(monkeypatch, keep_config):
    """make_twin on the ViLT adapter (network injected) ties the scales of a tied placement and only then."""
    net, vd, _ = build("viltvqa")
    ad = adapters.get("vqav2_vilt_ivon")
    monkeypatch.setattr(ad, "bundle", lambda seed: (net, vd))
    dual = ad.make_twin(1, torch.device("cpu"), "cvp", P.PLACEMENTS["all_sites"])
    tied = ad.make_twin(1, torch.device("cpu"), "cvp", TIED)
    assert tied.n_temperatures() == dual.n_temperatures() - sum("vis" in s.tags for s in tied.sites())


def test_method_grammar():
    """cvp_all_sites_tied: the _rr1113 protocol of a <rules>_<p> method, its fit file and report key in the grammar;
    resolved on the VLMs, refused where the twin has no modalities."""
    a = M.method("cvp_all_sites_tied")
    vilt = adapters.get("vqav2_vilt_ivon")
    assert a.scales(vilt) is TIED and a.tag == "_rr1113" and a.cap_rule
    assert a.stem(vilt) == "cvp_all_sites_tied_n10000_rr1113"
    assert names.method("cvp_all_sites_tied") == "cvp_all_sites_tied"
    assert names.method("cvp_all_sites_tied_n10000_rr1113") == "cvp_all_sites_tied_n10000_rr1113"
    for m in VLM.values():
        assert [b.name for b in M.resolve(["cvp_all_sites_tied"], adapters.get(m))] == ["cvp_all_sites_tied"]
    with pytest.raises(ValueError, match="no method 'cvp_all_sites_tied'"):
        M.resolve(["cvp_all_sites_tied"], adapters.get("cifar10_resnet20_ivon"))
