"""cvp.pipeline.split on random-init converter nets (CPU): the split forwards equal the unsplit ones bit for bit, and the
two hybrids reduce to the twin and to the MAP network when the variances on the sampled side are zero."""
import pytest
import torch

from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import adapters, convert as V
from cvp.pipeline.split import Split, cvp_to_mc, mc_moments
from cvp.sampling import FlatSampler

CPU = torch.device("cpu")
KINDS = [pytest.param("cnn", marks=pytest.mark.slow), "vit"]


def _build(kind: str):
    """(MAP network, variances, input, policy) of a random-init ResNet-20 or 2-block ViT, the cvp maps configured."""
    adapters.get("cifar10_resnet20_ivon" if kind == "cnn" else "cifar10_vitsubtiny_ivon").configure("cvp")
    torch.manual_seed(0)
    if kind == "cnn":
        from common.models import STANDARDMODELS
        net, policy = STANDARDMODELS["resnet20"](10, 32).eval(), V.CNN
    else:
        from cvp.models.networks import VisionTransformer
        net, policy = VisionTransformer(d=32, depth=2, h=2).eval(), V.VIT
    g = torch.Generator().manual_seed(1)
    vd = {k: torch.rand(v.shape, generator=g) * 1e-3 for k, v in net.named_parameters()}
    return net, vd, torch.randn(4, 3, 32, 32, generator=g), policy


def _zeroed(vd: dict, keep: set) -> dict:
    return {k: v if k in keep else torch.zeros_like(v) for k, v in vd.items()}


@pytest.mark.parametrize("kind", KINDS)
def test_split_forwards_are_the_unsplit_forwards(kind, keep_config):
    net, vd, x, policy = _build(kind)
    split = Split(V.convert(net, vd, policy, x[:1]), net)
    assert len(split.sites) >= (12 if kind == "cnn" else 7)
    with torch.no_grad():
        full, logits = split.twin(x), net(x)
        pairs, acts = split.twin_at(x, split.sites), split.map_at(x, split.sites)
        for i in split.sites:
            out = split.twin_from(i, pairs[i])
            assert torch.equal(out.mean, full.mean) and torch.equal(out.var, full.var), split.name(i)
            assert torch.equal(split.map_from(i, acts[i]), logits), split.name(i)
            pre_t, pre_m = split.tg.prefix(split.tnode[i])(x), split.mg.prefix(split.mnode[i])(x)   # compiled prefixes
            assert torch.equal(pre_t.mean, pairs[i].mean) and torch.equal(pre_t.var, pairs[i].var), split.name(i)
            assert torch.equal(pre_m, acts[i]), split.name(i)


@pytest.mark.parametrize("kind", KINDS)
def test_mc_to_cvp_without_prefix_variance_is_the_twin(kind, keep_config):
    """Prefix variances 0 and S = 1: the MC moments at the site are the MAP activation with variance 0, and the twin
    from there is the twin of the same variances (within the zero-variance maps' rounding, as test_convert's)."""
    net, vd, x, policy = _build(kind)
    probe = Split(V.convert(net, vd, policy, x[:1]), net)
    for i in (probe.sites[0], probe.sites[len(probe.sites) // 2]):
        vd_i = _zeroed(vd, probe.suffix_params(i))
        split = Split(V.convert(net, vd_i, policy, x[:1]), net)
        sampler = FlatSampler.from_named_variances(net, vd_i, CPU)
        with torch.no_grad():
            pair = mc_moments(split, x, [i], (1,), lambda k, sampler=sampler: sampler.draw())[1][i]
            out, full = split.twin_from(i, pair), split.twin(x)
        assert not pair.var.any()
        torch.testing.assert_close(out.mean, full.mean, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(out.var, full.var, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_cvp_to_mc_without_suffix_variance_or_sigma_is_the_map_net(kind, keep_config):
    """Suffix variances 0 and sigma 0 at the site: every draw is the MAP network from the site; from the MAP
    activation, the unsplit MAP network, bit for bit (shared and per-input eps alike)."""
    net, vd, x, policy = _build(kind)
    split = Split(V.convert(net, vd, policy, x[:1]), net)
    i = split.sites[len(split.sites) // 2]
    sampler = FlatSampler.from_named_variances(net, _zeroed(vd, set(vd) - split.suffix_params(i)), CPU)
    with torch.no_grad():
        logits, a = net(x), split.map_at(x, [i])[i]
        pair = ParamPair(a, torch.zeros_like(a))
        for eps in (torch.randn(3, *a.shape[1:]), torch.randn(3, *a.shape)):
            out = cvp_to_mc(split, i, pair, eps, lambda s: sampler.draw())
            assert out.shape == (3, *logits.shape)
            assert all(torch.equal(o, logits) for o in out)


def test_cvp_to_mc_is_differentiable(keep_config):
    """A fit's gradients reach the site's mean, variance and eps (the MAP suffix stays frozen)."""
    net, vd, x, policy = _build("vit")
    for p in net.parameters():
        p.requires_grad_(False)
    split = Split(V.convert(net, vd, policy, x[:1]), net)
    i = split.sites[1]
    with torch.no_grad():
        pair = split.twin_at(x, [i])[i]
    mean, var = pair.mean.clone().requires_grad_(), pair.var.clone().requires_grad_()
    eps = torch.randn(2, *mean.shape[1:], requires_grad=True)
    cvp_to_mc(split, i, ParamPair(mean, var), eps).logsumexp(-1).sum().backward()
    assert all(t.grad is not None and t.grad.abs().sum() > 0 for t in (mean, var, eps))
    zvar = (pair.var * (torch.rand(pair.var.shape) > 0.5)).requires_grad_()   # sigma 0 units: finite, zero gradients
    cvp_to_mc(split, i, ParamPair(mean, zvar), eps).logsumexp(-1).sum().backward()
    assert torch.isfinite(zvar.grad).all() and (zvar.grad[zvar == 0] == 0).all()


def test_plans_check_their_segments(keep_config):
    from cvp.pipeline.split import Plan, Segment
    for bad in [(Segment("cvp", 3), Segment("cvp")), (Segment("mc", 3), Segment("map")), (Segment("cvp", 3),),
            (Segment("cvp"), Segment("mc")), (Segment("tlu", 3), Segment("cvp"))]:
        with pytest.raises(ValueError):
            Plan(bad, 4)
    with pytest.raises(ValueError):
        Plan((Segment("cvp", 3), Segment("mc")))
    Plan((Segment("map", 3), Segment("mc")), 4)   # map -> mc: the points a + eps
    p = Plan((Segment("mc", 3), Segment("cvp", 5), Segment("map")), 4)
    assert [p.sampled(k) for k in range(3)] == [True, False, True]


def test_plan_scales_and_flops_split_the_whole_pass(keep_config):
    """The scales of a plan's segments partition the twin's sites; the segments' FLOPs add up to the twin's and the MAP
    network's FLOPs."""
    from cvp.pipeline.flops import count
    from cvp.pipeline.split import PLANS, Plan, Segment, plan_flops
    net, vd, x, policy = _build("vit")
    split = Split(V.convert(net, vd, policy, x[:1]), net)

    flops = lambda fn: count(fn)[0]
    total = {"map": flops(lambda: net(x[:1])), "cvp": flops(lambda: split.twin(x[:1]))}
    for i in split.sites:
        pre, suf = split.scale_sites(None, i), split.scale_sites(i, None)
        assert sorted(pre + suf) == list(range(len(split.twin.sites()))) and not set(pre) & set(suf)
        assert PLANS["cvp_to_mc"](i, 4).cvp_scales(split) == pre and PLANS["mc_to_cvp"](i, 4).cvp_scales(split) == suf
        for a, b in (("map", "cvp"), ("cvp", "map")):
            f = plan_flops(split, Plan((Segment(a, i), Segment(b))), x[:1])
            g = plan_flops(split, Plan((Segment(b, i), Segment(a))), x[:1])
            assert f[0] + g[1] == total[a] and f[1] + g[0] == total[b], split.name(i)


def test_plan_probs_gradient_is_the_gradient_under_each_draw(keep_config):
    """Under FlatSampler draws (weights written in place), plan_probs' gradients in the prefix scales and eps equal
    those of a forward with each draw's weights as separate tensors; back-propagating through cvp_to_mc's stacked
    draws does not."""
    from torch.nn.utils.stateless import _reparametrize_module

    from cvp.pipeline.split import PLANS, plan_probs, run_plan
    net, vd, x, policy = _build("vit")
    vd = {k: v * 100 for k, v in vd.items()}
    for p in net.parameters():
        p.requires_grad_(False)
    split = Split(V.convert(net, vd, policy, x[:1]), net)
    i, s = split.sites[1], 3
    plan = PLANS["cvp_to_mc"](i, s)
    scales = [split.twin.positions()[j].log_T for j in plan.cvp_scales(split)]
    sampler = FlatSampler.from_named_variances(net, vd, CPU, rng="counter")

    def draw(k):
        sampler.seed(100 + k)
        return sampler.draw()
    with torch.no_grad():
        units = run_plan(split, plan, x, stop=1).mean.shape[1:]
    eps0 = torch.randn(s, *units)
    t = torch.softmax(torch.randn(len(x), 10), -1)
    link = lambda z: torch.softmax(z, -1)

    def grads(fn):
        for q in scales:
            q.grad = None
        e = eps0.clone().requires_grad_()
        (-(t * fn(e).log()).sum(-1).mean()).backward()
        return [e.grad, *(q.grad.clone() for q in scales)]

    def reference(e):
        pair, out = run_plan(split, plan, x, stop=1), []
        for k in range(s):
            with torch.no_grad(), draw(k):
                w = {n: q.detach().clone() for n, q in split.mg.gm.named_parameters()}
            with _reparametrize_module(split.mg.gm, w):
                out.append(link(split.map_from(i, pair.mean + pair.var.clamp_min(0).sqrt() * e[k])))
        return torch.stack(out).mean(0)
    ref = grads(reference)
    mine = grads(lambda e: plan_probs(split, plan, x, link, {i: e}, draw))
    naive = grads(lambda e: link(cvp_to_mc(split, i, run_plan(split, plan, x, stop=1), e, draw)).mean(0))
    assert all(q.abs().sum() > 0 for q in ref)
    for a, b in zip(mine, ref):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-8)
    assert any((c - b).abs().max() > 1e-2 * b.abs().max() for c, b in zip(naive, ref))


@pytest.mark.parametrize("kind", ["vitb", *(pytest.param(k, marks=pytest.mark.slow) for k in ("viltvqa", "beitvqa",
    "beitnlvr2"))])
def test_head_split_of_the_hf_twins(kind, keep_config):
    """HeadSplit on a convert_hf twin: features then head is the twin's forward, the MAP twin's (mean_forward_mode) too;
    the scale sites split into prefix and head; the fixed head draws batched equal them one at a time."""
    import twin_fixtures as TF

    from cvp.pipeline.methods.hybrid import SuffixDraws, keyed
    from cvp.pipeline.split import HeadSplit, mean_mode
    from cvp.sampling import variances_from_var_params
    adapters.get({**TF.KINDS, **TF.VLM}[kind]).configure("cvp")
    net, vd, x, *_ = TF.build(kind)
    twin, mapt = TF.convert(kind, net, vd, x), TF.convert(kind, net, vd, x)
    post = variances_from_var_params(mapt)
    split = HeadSplit(twin, mapt, set(post))
    f, lg = split.sites
    with torch.no_grad():
        full, pair = twin(x), split.twin_at(x, [f])[f]
        out = split.twin_run(f, pair, None)
        assert torch.equal(out.mean, full.mean) and torch.equal(out.var, full.var)
        with mean_mode():
            want = mapt(x).mean
        a = split.map_at(x, [f])[f]
        assert torch.equal(split.map_run(f, a, None), want) and torch.equal(split.map_run(lg, want, None), want)
    every = list(range(len(twin.sites())))
    assert sorted(split.scale_sites(None, f) + split.scale_sites(f, None)) == every == split.scale_sites(None, lg)
    assert split.suffix_params(f) and all(n.startswith("net.classifier.") for n in split.suffix_params(f))
    draws = SuffixDraws(split, f, keyed(FlatSampler.from_named_variances(mapt, post, CPU, "counter"),
        lambda k: 100 + k), 3)
    pts = a[None] + torch.randn(3, *a.shape, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        one = []
        for k in range(3):
            with draws(k):
                one.append(split.map_run(f, pts[k], None))
        torch.testing.assert_close(draws.batched(pts), torch.stack(one), rtol=1e-5, atol=1e-6)
        assert not torch.allclose(one[0], split.map_run(f, pts[0], None))   # a draw moves the head weights
