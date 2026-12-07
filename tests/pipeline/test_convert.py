"""CPU: the converted twins (cvp.pipeline.convert, convert_hf) against the stored fixtures of the hand-written twins
(tests/fixtures/twins, twin_fixtures.py) and against MC.

Per family kind, on one CPU thread: the site list (kind, channels, tags; all but the CNNs also the names), the rule of
every rule-layer call and the logit mean and variance with a random scale at every site under every rule set of the
kind's adapter match the fixture (twin_fixtures.match); so do a per-channel placement and, on the seed-0 checkpoints, the stored
fits through the adapter's make_twin. Also: the placements compile to the legacy scale modes and masks, an op without a
rule stops the build, the alpha view's variance scaling reaches every variance, the fit helpers read a converted twin,
and the converted twins' logit variance tracks MC weight draws.
"""
import pytest
import torch
import twin_fixtures
from torch import nn
from twin_fixtures import CNN_ARCHS, KINDS, VLM, bits, build, convert, load, match

from cvp.evaluation.names import map_call
from cvp.pipeline import adapters, convert as V, placement as P
from cvp.pipeline.adapters import cnn as CNN
from cvp.sampling import FlatSampler

FAST = {"resnet20", "vitsubtiny", "vitb"}   # the kinds of the fast suite; every other kind is marked slow
CPU = torch.device("cpu")


def _kinds(keys=KINDS):
    return [k if k in FAST else pytest.param(k, marks=pytest.mark.slow) for k in keys]


@pytest.fixture(autouse=True)
def one_thread():
    """The fixtures were recorded on one thread: a CPU kernel may sum in another order on more."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _fixture(kind: str):
    """(fixture, network, variances, input); the rebuilt network must be the recorded one."""
    fx = load(kind)
    net, vd, x, *_ = build(kind)
    got = (sum(float(p.double().sum()) for p in net.state_dict().values() if p.is_floating_point()),
        sum(float(v.double().sum()) for v in vd.values()))
    same = all(torch.equal(x[k], fx["x"][k]) for k in x) if isinstance(x, dict) else torch.equal(x, fx["x"])
    assert got == fx["fingerprint"] and same, f"{kind}: the random-init network changed"
    return fx, net, vd, x


def _run(twin, x) -> tuple:
    torch.manual_seed(5)
    with torch.no_grad():
        out = twin(x)
    return out.mean, out.var


@pytest.mark.parametrize("kind", _kinds())
def test_twin_matches_fixture(kind):
    fx, net, vd, x = _fixture(kind)
    ad = adapters.get(KINDS[kind])
    names = kind not in CNN_ARCHS and kind != "resnet18_224"
    key = (lambda s: s) if names else (lambda s: s[1:])
    for rules, want in fx["rules"].items():
        ad.configure(rules)
        twin = convert(kind, net, vd, x)
        assert [key((s.name, s.kind, s.channels, s.tags)) for s in twin.sites() if "cut" not in s.tags] == \
            [key(s) for s in fx["sites"]]
        with torch.no_grad():
            for m, v in zip(twin.positions(), fx["log_T"]):
                m.log_T.copy_(v.reshape(1))
        assert V.map_calls(twin, x) == [(k, map_call(s)) for k, s in want["calls"]], (kind, rules)
        assert match(_run(twin, x), (want["mean"], want["var"])), (kind, rules)


@pytest.mark.parametrize("kind", _kinds(k for k in KINDS if k not in ("vitsubtiny", "vitb16")))
def test_per_channel_matches_fixture(kind):
    """prenl_chan with random per-channel scales: the CNN kinds load {position: log_T}, the ViTs the hand twins'
    per-channel fit format, ResNet-50 the values by position."""
    fx, net, vd, x = _fixture(kind)
    want = fx["chan"]
    adapters.get(KINDS[kind]).configure("cvp")
    twin = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS["prenl_chan"])
    if "values" in want:
        with torch.no_grad():
            for m, v in zip(twin.positions(), want["values"]):
                if v is not None:
                    m.log_T.copy_(v)
    elif kind in CNN_ARCHS or kind == "resnet18_224":
        CNN.load_temperatures(twin, want["state"])
    else:
        twin.load_temperatures(want["state"])
    assert twin.n_temperatures() == want["n_temperatures"]
    assert match(_run(twin, x), (want["mean"], want["var"])), kind


@pytest.mark.parametrize("kind", list(VLM))
def test_vlm_twin_matches_fixture(kind, keep_config):
    """The VLM kinds (convert_hf.hf_vlm): the sites, the rule calls and the logit pair at all_sites and at base with
    the fixture's random scales under both rule sets, the legacy masks of four placements, the MAP logits in
    mean_forward_mode and one FlatSampler draw over the twin's variances (the hand twins' weight order)."""
    from cvp.models.cvp.config import config as cvp_config
    from cvp.sampling import variances_from_var_params
    fx, net, vd, x = _fixture(kind)
    ad = adapters.get(VLM[kind])
    for rules, want in fx["rules"].items():
        ad.configure(rules)
        for name in ("all_sites", "base"):
            twin = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS[name])
            assert [(s.name, s.kind, s.channels, s.tags) for s in twin.sites()] == fx["sites"]
            with torch.no_grad():
                for m, v in zip(twin.positions(), fx["log_T"]):
                    m.log_T.copy_(v.reshape(1))
            got = _run(twin, x)
            assert match(got, (want["mean"], want["var"]) if name == "all_sites" else want["base"]), (kind, rules, name)
        assert V.map_calls(twin, x) == [(k, map_call(s)) for k, s in want["calls"]], (kind, rules)
    for name, mask in fx["masks"].items():
        twin = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS[name])
        assert [m.log_T.requires_grad for m in twin.positions()] == mask, (kind, name)
    ad.configure("cvp")
    twin = V.place_scales(convert(kind, net, vd, x), None)
    post = variances_from_var_params(twin)
    assert [tuple(v.shape) for v in post.values()] == fx["var_order"]
    cvp_config.mean_forward_mode = True
    try:
        assert match((_run(twin, x)[0],), (fx["map"],))
        sampler = FlatSampler.from_named_variances(twin, post, CPU)
        torch.manual_seed(3)
        with sampler.draw():
            assert match((_run(twin, x)[0],), (fx["draw"],))
    finally:
        cvp_config.mean_forward_mode = False


def test_cnn_placements_are_the_legacy_modes():
    """Every legacy scale mode of the CNN twins (under its placement name): the converted twin's positions hold the
    same initial log_T, trainable flag and act, and the same count of temperatures."""
    fx, net, vd, x = _fixture("resnet20")
    for name, want in fx["placements"].items():
        twin = V.place_scales(convert("resnet20", net, vd, x), P.PLACEMENTS[name])
        got = [(m.log_T.detach(), m.log_T.requires_grad, m.mode) for m in twin.positions()]
        assert len(got) == len(want["positions"]) and twin.n_temperatures() == want["n_temperatures"], name
        assert all(torch.equal(a, c) and b == d and e == f for (a, b, e), (c, d, f) in zip(got, want["positions"]))


@pytest.mark.parametrize("kind", _kinds(("vitti4", "vits4", "resnet50")))
def test_masks_are_the_legacy_masks(kind):
    """The ViTs' legacy masks over the layout, ResNet-50's per scale vector (None: the vector stays frozen)."""
    fx, net, vd, x = _fixture(kind)
    for name, want in fx["masks"].items():
        twin = V.place_scales(convert(kind, net, vd, x), P.PLACEMENTS[name])
        on = [m.log_T.requires_grad for m in twin.positions()]
        if kind != "resnet50":
            assert on == want, name
            continue
        names = [twin.sites()[i].name.split(":")[0] for i in twin._layout]
        for vec, mask in want.items():
            got = [o for o, n in zip(on, names) if n == vec]
            assert got == (mask or [False] * len(got)) and (got or mask is None), (name, vec)


def test_channel_offsets_raise():
    """A per-channel offset or affine scale on [B, C, H, W]: VarianceScale would broadcast it over the width."""
    _, net, vd, x = _fixture("resnet20")
    with pytest.raises(NotImplementedError):
        V.place_scales(convert("resnet20", net, vd, x), P.Placement(lambda s: True, shape="channel", act="affine"))


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.slow
def test_stored_fits_match_fixture(kind):
    """Seed 0: the stored fits (cvp at cvp_placement, streamlining's cached logit scalar, a per-channel fit) load into
    the adapter's twin with the recorded output; ResNet-50's cvp row is a random four-vector state."""
    from cvp.pipeline.methods import method
    fx = load(kind)
    for model, rec in fx["stored"].items():
        ad = adapters.get(model)
        if not ad.checkpoint(0).exists():
            pytest.skip(f"no {model} seed-0 checkpoint")
        x = torch.randn(2, 3, rec["size"], rec["size"], generator=torch.Generator().manual_seed(0))
        for name, want in ((k, v) for k, v in rec.items() if k != "size"):
            a = method(name)
            twin = ad.make_twin(0, CPU, a.rules, a.scales(ad))
            assert isinstance(twin, V.ConvertedTwin)
            if want["fit"] is not None and not (ad.dir() / want["fit"]).exists():
                pytest.skip(f"no stored fit {want['fit']} of {model}")
            state = want["state"] if want["fit"] is None else \
                torch.load(ad.dir() / want["fit"], map_location="cpu", weights_only=False)["state"]
            if a.cached:
                state = {len(twin.positions()) - 1: state["log_T"].reshape(1)}
            ad.load_temperatures(twin, state)
            assert match(_run(twin, x), (want["mean"], want["var"])), (model, name)


class _Odd(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.act = nn.SiLU()

    def forward(self, x):
        return torch.sin(self.act(self.fc(x))).cumsum(-1)


def test_unknown_ops_stop_the_build():
    """Every op without a rule is listed with where it occurs; nothing is built."""
    net = _Odd().eval()
    vd = {k: torch.zeros_like(v) for k, v in net.named_parameters()}
    with pytest.raises(V.Unmapped) as err:
        V.convert(net, vd, V.CNN, torch.randn(1, 4))
    assert [(o, t) for o, t, _ in err.value.missing] == [("call_module", "SiLU"), ("call_function", "sin"),
        ("call_method", "cumsum")]
    print(err.value)


@pytest.mark.parametrize("kind", ["resnet20", "vitsubtiny"])
def test_alpha_view_scales_every_variance(kind):
    """views.alpha.scale_variances on a converted twin equals the twin converted from the scaled variances."""
    from cvp.pipeline.views.alpha import scale_variances
    _, net, vd, x = _fixture(kind)
    adapters.get(KINDS[kind]).configure("cvp")
    twin = convert(kind, net, vd, x)
    scale_variances(twin, 4.0)
    assert bits(_run(twin, x), _run(convert(kind, net, {k: v * 4.0 for k, v in vd.items()}, x), x))


@pytest.mark.parametrize("kind", [pytest.param("cnn", marks=pytest.mark.slow), "vit"])
def test_converted_twin_tracks_mc(kind):
    """The moment rules on converter-built nets: zero variance gives the MAP logits; the median ratio of the logit
    variance to that of 256 MC weight draws is within a factor 1.5 (a 2-block sub-tiny ViT) or 2.5 (a random-init
    ResNet-20 at ess 5e4: the rules' independence assumptions over 19 FRN + TLU units)."""
    from common.models import STANDARDMODELS
    from ivon import IVON

    from cvp.models.loaders import ivon_var_dict as _build_var_dict
    adapters.get("cifar10_resnet20_ivon" if kind == "cnn" else "cifar10_vitsubtiny_ivon").configure("cvp")
    torch.manual_seed(0)
    if kind == "cnn":
        net, x = STANDARDMODELS["resnet20"](10, 32).eval(), torch.randn(8, 3, 32, 32)
        opt = IVON(net.parameters(), lr=0.2, ess=5e4, hess_init=0.5, weight_decay=2e-4)
        vd, sampler = _build_var_dict(net, opt), FlatSampler.from_optimizer(opt, CPU)
    else:
        from cvp.models.networks import VisionTransformer
        net, x = VisionTransformer(d=32, depth=2, h=2).eval(), torch.randn(8, 3, 32, 32)
        g = torch.Generator().manual_seed(1)
        vd = {k: torch.rand(v.shape, generator=g) * 1e-3 for k, v in net.named_parameters()}
        sampler = FlatSampler.from_named_variances(net, vd, CPU)
    twin = V.convert(net, vd, V.CNN if kind == "cnn" else V.VIT, x[:1])
    zero = V.convert(net, {k: torch.zeros_like(v) for k, v in vd.items()}, V.CNN if kind == "cnn" else V.VIT, x[:1])
    with torch.no_grad():
        torch.testing.assert_close(zero(x).mean, net(x), rtol=1e-4, atol=1e-5)
        out = twin(x)
        draws = []
        for _ in range(256):
            with sampler.draw():
                draws.append(net(x))
    ratio = (out.var / torch.stack(draws).var(0)).median().item()
    bound = 2.5 if kind == "cnn" else 1.5
    assert 1 / bound < ratio < bound, ratio


def test_fixtures_match_within_rtol_on_another_cpu(monkeypatch):
    """On another CPU type the fixtures gate within twin_fixtures.RTOL instead of bit for bit."""
    monkeypatch.setattr(twin_fixtures, "cpu_model", lambda: "another CPU")
    test_twin_matches_fixture("vitb")
    want = load("vitb")["rules"]
    mean, var = next(iter(want.values()))["mean"], next(iter(want.values()))["var"]
    assert not match((mean * (1 + 1e-4), var), (mean, var))


def test_hf_vit_checkpointing_keeps_outputs_and_gradients(monkeypatch):
    """The converted ViT-B twin checkpoints each layer under autograd: same outputs and scale gradients as without."""
    from cvp.pipeline import convert_hf as H

    def grads():
        net, vd, x = build("vitb")
        twin = convert("vitb", net, vd, x)
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for m in twin.positions():
                m.log_T.copy_(torch.randn(m.log_T.shape, generator=g) * 0.1)
        out = twin(x)
        (out.mean.sum() + out.var.sum()).backward()
        return (out.mean.detach(), out.var.detach()), [m.log_T.grad.clone() for m in twin.positions()]

    adapters.get(KINDS["vitb"]).configure("cvp")
    out, g = grads()
    monkeypatch.setattr(H, "checkpoint", lambda fn, *a, **k: fn(*a))
    out_ref, g_ref = grads()
    assert bits(out, out_ref) and all(torch.equal(a, b) for a, b in zip(g, g_ref))
