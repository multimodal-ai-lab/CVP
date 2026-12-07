"""CPU: the every-layer offsets of Tab. 7 on the converted twins beyond the CNNs.

The offsets at each model's paper placement (cvp_layer_<act> on ResNet-50, cvp_layer_noattn_<act> on ViT-Ti / S, the
attention contexts left out) resolve with the CNNs' protocol (lr 0.01, no cap rule), and their fit state
(ConvertedTwin.vector_state, {position index: log_T}) loads back into a fresh twin with the same output, on the
random-init ViT and ResNet-50 of the twin fixtures.
"""
from types import SimpleNamespace

import pytest
import torch
from twin_fixtures import build, convert

from cvp.pipeline import adapters, convert as V, methods as M, placement as P


def test_noattn_offsets_leave_out_the_attention_context():
    sites = P.vit_sites(2, "11n+4")
    ad = SimpleNamespace(cvp_placement="layer_noattn")
    for act in P.ACTS[1:]:
        p = M.method(f"cvp_layer_noattn_{act}").scales(ad)
        assert p.act == act and P.mask(sites, p) == P.mask(sites, P.PLACEMENTS["layer_noattn"]), act
        assert P.mask(sites, M.method(f"cvp_layer_{act}").scales(ad)) == [True] * len(sites), act


@pytest.mark.parametrize("model, place", [("cifar100_vitti4_ivon", "layer_noattn"),
    ("cifar100_vits4_ivon", "layer_noattn"),
    pytest.param("imagenet_resnet50_ivon", "layer", marks=pytest.mark.slow)])   # its adapter's import: 7 s
def test_offsets_resolve(model, place):
    ad = adapters.get(model)
    names = [f"cvp_{place}_{act}" for act in P.ACTS[1:]]
    got = M.resolve(names, ad)
    assert [a.name for a in got] == names
    assert all((a.tag, a.cap_rule) == ("_lr0.01", False) for a in got)
    assert [a.fit_name(ad, 0) for a in got] == [f"{n}_n10000_lr0.01" for n in names]


@pytest.mark.parametrize("kind, model, place", [("vitsubtiny", "cifar10_vitsubtiny_ivon", "layer_noattn"),
    ("resnet50", "imagenet_resnet50_ivon", "layer")])
@pytest.mark.parametrize("act", P.ACTS[1:])
def test_offset_state_round_trip(kind, model, place, act):
    """Random trained values: the twin's state loads into a fresh twin with the same log_T and output; only the
    picked sites train their act (two parameters for affine / affstd), every other site stays a frozen T = 1."""
    net, vd, x, *_ = build(kind)
    make = lambda: convert(kind, net, vd, x)
    ad = adapters.get(model)
    ad.configure("cvp")
    placement = P.PLACEMENTS[f"{place}_{act}"]
    twin = V.place_scales(make(), placement)
    picked = [P.picks(placement, twin.sites()[i]) for i in twin._layout]
    assert any(picked) and (kind == "resnet50" or not all(picked))   # the ViT leaves its attention contexts out
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for m, on in zip(twin.positions(), picked):
            assert m.mode == (act if on else "scale") and m.log_T.requires_grad == on
            if on:
                m.log_T.add_(0.5 * torch.randn(m.log_T.shape, generator=g))
    assert twin.n_temperatures() == sum(picked) * (1 if act == "offset" else 2)
    state = ad.temperature_state(twin)
    assert sorted(state) == list(range(len(picked)))
    fresh = V.place_scales(make(), placement)
    ad.load_temperatures(fresh, state)
    assert all(torch.equal(a.log_T, b.log_T) for a, b in zip(twin.positions(), fresh.positions()))
    with torch.no_grad():
        want, got, base = twin(x), fresh(x), V.place_scales(make(), placement)(x)
    assert torch.equal(got.mean, want.mean) and torch.equal(got.var, want.var)
    assert not torch.equal(base.var, want.var)
