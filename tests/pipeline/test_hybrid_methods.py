"""cvp.pipeline.methods.hybrid on a random-init 2-block ViT behind the fake adapter (CPU): a fit at lr 0 keeps every
fitted plan's test predictive at its no-refit hybrid's (restart_curve's draws, the fixed sets), the fixed sets repeat,
gradients reach the plan's CVP scales and trainable eps points (batched, in chunks of draws and per draw alike), a
fixed set's per-batch reduction equals the in-memory predictive, MI and energy distance, the fit noise has its own
keys, the score step writes every plan's row, and fit_kls gives a budget fit's holdout loss minus the teacher's
entropy (the noise-only fit; the joint fit's diagnostics run), and a joint fit leaves the scales that the placement
does not train (layer_noattn: the attention context outputs) at T = 1."""
import contextlib
import dataclasses

import numpy as np
import pytest
import torch
from fake import CPU, FakeAdapter, make_inputs
from test_split import _build

from cvp.evaluation import reports
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import capture, cli, config, convert as V, energy as ED, fitting as FIT, score as SC
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.config import HYBRID_STREAM, SEED_STRIDE, batch_seed
from cvp.pipeline.methods import base as B, hybrid as H, resolve
from cvp.pipeline.methods.twin import TwinMethod
from cvp.pipeline.split import cvp_to_mc, mc_moments
from cvp.sampling.counter_rng import STREAMS, rows_normal

S, SITE = 3, 1   # draws; the site: split.sites[SITE]


class ViTAdapter(FakeAdapter):
    """The fake adapter over test_split's random-init ViT on 24 random images, its twin from the converter at the
    ViTs' paper placement (layer_noattn: the attention context outputs have mask 0)."""
    score_batch = 8
    head_attr = "head"
    cvp_placement = "layer_noattn"

    def __init__(self, root):
        super().__init__(root, n=24, n_classes=10)
        self.net, self.vd, _, self.policy = _build("vit")
        g = torch.Generator().manual_seed(3)
        self.x = torch.randn(24, 3, 32, 32, generator=g)
        self.vd = {k: v * 30 for k, v in self.vd.items()}

    def load(self, seed, dev):
        for p in self.net.parameters():
            p.requires_grad_(False)
        names = list(dict(self.net.named_parameters()))
        groups = [{"params": [p], "ess": 1.0, "hess": 1 / self.vd[n].flatten() - 1e-3, "weight_decay": 1e-3}
            for n, p in zip(names, self.net.parameters())]
        return self.net, type("Post", (), {"param_groups": groups})()

    def variances(self, post) -> dict:
        return self.vd

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        from cvp.pipeline import adapters
        adapters.get("cifar10_vitsubtiny_ivon").configure(rules, n_draws)

    def build_twin(self, seed, dev, scales):
        return V.place_scales(V.convert(self.net, self.vd, self.policy, self.x[:1]), scales)

    temperature_state = ModelAdapter.temperature_state
    load_temperatures = ModelAdapter.load_temperatures
    probit = ModelAdapter.probit


@pytest.fixture
def ad(tmp_path, monkeypatch, keep_config):
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    a = ViTAdapter(tmp_path / "m")
    a.model, a.m_values = "fake_hybrid", (1, 2, 4, 8, 16)
    (tmp_path / "m").mkdir()
    monkeypatch.setitem(reports.REPORT_DIRS, a.model, str(tmp_path / "m"))
    make_inputs(a)
    cvp = TwinMethod("cvp", "cvp", "cvp_placement")
    twin = a.make_twin(0, CPU, "cvp", cvp.scales(a))
    g = torch.Generator().manual_seed(4)
    state = {k: v + 0.1 * torch.randn(v.shape, generator=g) for k, v in a.temperature_state(twin).items()}
    cli.save_pt(B.fit_path(a, 0, "cvp"), {"state": state, "lr": 0.01, "flags": [], "grid": {}})
    return a


def _ctx(ad):
    z = np.load(ad.testref_path(0))
    ctx = B.Context(ad, 0, CPU, torch.as_tensor(z["map_probs"]), z["question_id"], z["labels"])
    ctx.ed_points = SC.Scoring(ad, 0, CPU, z).ed_points
    return ctx


def _reference(m: H.HybridMethod, ad, ctx, points=None) -> torch.Tensor:
    """The no-refit hybrid as restart_curve computed it before plans: the logit means of a plan that ends in cvp, else
    the probabilities ([N, S, K] for a sampled suffix; map2mc: the MAP activation plus `points` under the full
    draws)."""
    p = m.parts(ad, 0, CPU)
    p.twin.load_temperatures(p.paper)
    sp, i, out, row0 = p.split, m.site, [], 0
    link = lambda z: torch.softmax(z, -1)
    for b, (x, *_) in enumerate(ctx.loader):
        if m.study in ("mc_to_cvp", "map_to_cvp"):
            p.sampler.seed(batch_seed(HYBRID_STREAM, b))
            a = sp.map_at(x, [i])[i]
            pair = mc_moments(sp, x, [i], (S,), lambda k: p.sampler.draw())[S][i] if m.study == "mc_to_cvp" else \
                ParamPair(a, torch.zeros_like(a))
            out.append(sp.twin_from(i, pair).mean)
            continue
        if m.study == "map_to_mc":
            a = sp.map_at(x, [i])[i]
            _, draw = H.fixed_set(p.sampler, m.fixed, S, a.shape[1:], CPU)
            pd = []
            for k in range(S):
                with draw(k):
                    pd.append(link(sp.map_from(i, a + points[k])))
            out.append(torch.stack(pd, 1))
            continue
        if m.study == "map_to_cvp_to_mc":   # MAP up to i, CVP from i to the points site
            a = sp.map_at(x, [i])[i]
            pair = sp.twin_run(i, ParamPair(a, torch.zeros_like(a)), m.to)
            _, draw = H.fixed_set(p.sampler, m.fixed, S, pair.mean.shape[1:], CPU)
            out.append(link(cvp_to_mc(sp, m.to, pair, points, draw)).transpose(0, 1))
            row0 += len(x)
            continue
        pair = sp.twin_at(x, [i])[i]
        if m.study == "cvp_to_map_mean":
            out.append(link(sp.map_from(i, pair.mean)))
        elif m.noise == "a":
            p.sampler.seed(batch_seed(HYBRID_STREAM, b))
            draw = (lambda k: p.sampler.draw()) if m.study == "cvp_to_mc" else (lambda k: contextlib.nullcontext())
            pd = []
            for k in range(S):
                eps = rows_normal(row0, len(x), k, 1, pair.mean[0].numel(), H.DRAWS_PER_ROW, i,
                    stream=STREAMS["hybrid"]).view(1, *pair.mean.shape)
                pd.append(link(cvp_to_mc(sp, i, pair, eps, draw)[0]))
            out.append(torch.stack(pd, 1))
        else:
            points, draw = H.fixed_set(p.sampler, m.fixed, S, pair.mean.shape[1:], CPU)
            out.append(link(cvp_to_mc(sp, i, pair, points, draw)).transpose(0, 1))
        row0 += len(x)
    return torch.cat(out)


FITTED = ["h_mc2cvp_at{i}_S3", "h_map2cvp_at{i}", "h_cvp2mc_at{i}_S3_a", "h_cvp2mc_at{i}_S3_b1", "h_cvp2mc_at{i}_S3_c0",
    "h_cvp2map_at{i}", "h_cvp2maps_at{i}_S3_a", "h_cvp2mc_at{i}_S3_c0_frozen", "h_sl2mc_at{i}_S3_c0_frozen",
    "h_map2mc_at{i}_S3_c0_frozen", "h_map2cvp2mc_at{i0}_to{i}_S3_c0"]


@pytest.mark.slow
@pytest.mark.parametrize("name", FITTED)
def test_lr0_fit_keeps_the_no_refit_hybrid(name, ad, monkeypatch):
    monkeypatch.setattr(TwinMethod, "cfg", lambda self, *a, **k: dataclasses.replace(B.Method.cfg(self, *a, **k),
        lr=0.0, n_epochs=1))
    probe = H.HybridMethod("h_map2cvp_at0")
    i0, i = probe.parts(ad, 0, CPU).split.sites[SITE - 1:SITE + 1]
    m = H.HybridMethod(name.format(i=i, i0=i0))
    m._parts = None if m.study == "sl_to_mc" else probe._parts
    fit = m.fit(ad, 0, CPU)
    paper = m.parts(ad, 0, CPU).paper
    trained = fit["grid"][fit["lr"]]["n_trainable"] - fit["grid"][fit["lr"]]["n_eps"]
    pp = m.parts(ad, 0, CPU)   # the plan's scales that the placement trains (the cut site cls_out is in no layout)
    assert trained == 0 if m.frozen else trained == len({k for k in m.plan().cvp_scales(pp.split) if pp.twin._mask[k]}
        & set(pp.twin.layout())) > 0
    assert all(torch.equal(paper[k], fit["state"]["scales"][k]) for k in paper)
    out = m.predict(ad, 0, fit, _ctx(ad))[m.name]
    points = fit["state"]["eps"]
    if m.study == "map_to_mc":   # the start: U(-sqrt 3, sqrt 3) x the per-unit MC std
        assert (m._unit_std > 0).all() and (points.abs() <= 3 ** 0.5 * m._unit_std + 1e-6).all()
        assert (points.abs() > 0.5 * 3 ** 0.5 * m._unit_std).float().mean() > 0.3
    want = _reference(m, ad, _ctx(ad), points)
    if out.spec["kind"] != "points":
        got = out.spec["mu"] if out.spec["kind"] == "gauss" else out.spec["probs"]
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)
        return
    q = want.mean(1)   # a fixed set's atoms, reduced per test batch: the in-memory mean, MI and "points" ED
    sc = SC.Scoring(ad, 0, CPU, np.load(ad.testref_path(0)))
    sc._draws()
    ed = ED.method_ed({"kind": "points", "probs": want}, sc.draws, sc.w, CPU, config.NOISE)
    torch.testing.assert_close(out.q, q, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(out.mi, SC.heads.entropy("softmax", q) - SC.heads.entropy("softmax", want).mean(1),
        rtol=1e-5, atol=1e-6)
    assert out.spec["s"] == S and all(torch.allclose(out.spec["ed"][g], ed[g], rtol=1e-5, atol=1e-6) for g in ed)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["h_cvp2mc_at{i}_S3_c0_n20", "h_cvp2mc_at{i}_S3_c0_frozen_n20"])
def test_fit_kls_holdout_is_the_best_holdout_kl(name, ad, monkeypatch):
    monkeypatch.setattr(TwinMethod, "cfg", lambda self, *a, **k: dataclasses.replace(B.Method.cfg(self, *a, **k),
        n_epochs=2))
    ad.fit_n = 24
    probe = H.HybridMethod("h_map2cvp_at0")
    m = H.HybridMethod(name.format(i=probe.parts(ad, 0, CPU).split.sites[SITE]))
    m._parts = probe._parts
    fit = m.fit(ad, 0, CPU)
    d = m.fit_kls(ad, 0, CPU, fit)
    hold = m.data(m.adapter(ad), 0, CPU)[1]
    entropy = FIT.holdout_entropy("softmax", FIT.Teacher(ad.teacher_path(0), CPU), hold)
    assert len(hold.dataset) == 5 and len(m.split(m.adapter(ad), 0)[0]) == 16 and min(d.values()) > 0
    assert d["holdout_entropy"] == pytest.approx(entropy, abs=1e-7)
    if m.frozen:   # a frozen fit's holdout loss is the KL at the points it fitted
        assert d["holdout_kl"] == pytest.approx(fit["grid"][fit["lr"]]["best_holdout_nll"] - entropy, abs=1e-5)


@pytest.mark.slow
def test_a_joint_fit_keeps_the_mask0_scales_at_one(ad, monkeypatch):
    """A joint fit (cvp2mc c0 at the last cut site) over a cvp segment that holds mask-0 scales (ctx_out): those stay
    frozen during the fit and at T = 1 in the fit state, while the segment's mask-1 scales move."""
    monkeypatch.setattr(TwinMethod, "cfg", lambda self, *a, **k: dataclasses.replace(B.Method.cfg(self, *a, **k),
        n_epochs=1))
    probe = H.HybridMethod("h_map2cvp_at0")
    p = probe.parts(ad, 0, CPU)
    m = H.HybridMethod(f"h_cvp2mc_at{p.split.sites[-1]}_S{S}_c0")
    m._parts = probe._parts
    lay, seg = p.twin.layout(), set(m.plan().cvp_scales(p.split))
    off = [j for j, k in enumerate(lay) if k in seg and not p.twin._mask[k]]
    on = [j for j, k in enumerate(lay) if k in seg and p.twin._mask[k]]
    assert off and on and all(p.twin.sites()[lay[j]].kind == "attn_ctx" for j in off)
    seen, calibrate = [], FIT.calibrate

    def spy(*a, **k):
        seen.append([q.log_T.requires_grad for q in p.twin.positions()])
        return calibrate(*a, **k)
    monkeypatch.setattr(FIT, "calibrate", spy)
    fit = m.fit(ad, 0, CPU)
    start, got = p.paper["log_T"], fit["state"]["scales"]["log_T"]
    assert seen and not any(seen[0][j] for j in off) and all(seen[0][j] for j in on)
    assert all(start[j] == 0 and got[j] == 0 for j in off) and any(got[j] != start[j] for j in on)


def test_learned_point_names_need_c_and_map2mc_frozen():
    for bad in ("h_map2mc_at3_S16_c0", "h_sl2mc_at3_S16_b0", "h_cvp2mc_at3_S16_b0_frozen", "h_map2mc_at3_c0_frozen",
            "h_map2cvp2mc_at3_S16_c0", "h_map2cvp2mc_at3_to5_S16_c0_frozen",
            "h_map2cvp2mc_at3_to5_S16_b0", "h_cvp2mc_at3_to5_S16_c0", "h_cvp2mc_at3_S16_b0_elr0.03",
            "h_cvp2mc_at3_S16_c0_acc0", "h_cvp2mc_at3_S16_b0_acc2_paper"):
        with pytest.raises(ValueError):
            H.HybridMethod(bad)
    m = H.HybridMethod("h_sl2mc_at3_S16_c2_frozen")
    assert (m.study, m.rules_name, m.frozen, m.fixed) == ("sl_to_mc", "streamlining", True, 2)
    assert m.lr == H.EPS_LR and H.HybridMethod("h_cvp2mc_at3_S16_c0").lr == H.EPS_LR   # learned points: no lr grid
    assert H.HybridMethod("h_cvp2mc_at3_S16_b0").lr == H.LR
    e = H.HybridMethod("h_cvp2mc_at3_S16_c0_elr0.3")   # the eps lr by name; the scales keep LR
    assert e.lr == e.settings["eps_lr"] == 0.3
    t = H.HybridMethod("h_map2cvp2mc_at3_to5_S16_c0")
    assert [(g.mode, g.until) for g in t.plan().segments] == [("map", 3), ("cvp", 5), ("mc", None)] and t.pt == 5


def test_acc_multiplies_the_effective_batch(tmp_path):
    a = FakeAdapter(tmp_path)
    for model in ("cifar10_resnet20_ivon", "obqa_llama2_lora_ivon"):   # one batch / micro-batches (MICRO_BATCH)
        a.model = model
        k1, k4 = (H.HybridMethod(n).knobs(a) for n in ("h_cvp2mc_at3_S16_c0_elr0.03", "h_cvp2mc_at3_S16_c0_elr0.03_acc4"))
        assert k4["batch"] * k4["accum"] == 4 * k1["batch"] * k1["accum"]
        assert (k4["batch"], k4["accum"]) == ((k1["batch"], 4 * k1["accum"]) if model in H.MICRO_BATCH else
            (4 * k1["batch"], 1))
    assert H.HybridMethod("h_cvp2mc_at3_S16_c0_elr0.03_acc4").lr == 0.03


def test_fixed_sets_repeat_and_differ(ad):
    probe = H.HybridMethod("h_map2cvp_at0")
    i = probe.parts(ad, 0, CPU).split.sites[SITE]
    outs = []
    for j in (0, 0, 1):
        m = H.HybridMethod(f"h_cvp2mc_at{i}_S{S}_b{j}_paper")
        m._parts = probe._parts
        outs.append(m.predict(ad, 0, None, _ctx(ad))[m.name].q)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])
    p = probe.parts(ad, 0, CPU)
    e4, _ = H.fixed_set(p.sampler, 0, 4, (5,), CPU)
    e2, _ = H.fixed_set(p.sampler, 0, 2, (5,), CPU)
    assert torch.equal(e4[:2], e2)


def test_gradients_reach_the_plan_scales_and_eps(ad):
    probe = H.HybridMethod("h_map2cvp_at0")
    p = probe.parts(ad, 0, CPU)
    i = p.split.sites[SITE]
    m = H.HybridMethod(f"h_cvp2mc_at{i}_S{S}_c0")
    m._parts, m.teacher = probe._parts, lambda ids: torch.full((len(ids), 10), 0.1)
    keep = set(m.plan().cvp_scales(p.split))
    for k, q in enumerate(p.twin.positions()):
        q.log_T.requires_grad_(k in keep)
    x = ad.x[:4]
    units = m.units(p, x[:1])
    hyb = m.hybrid(p, units, CPU, lr_eps=0.03)
    m.loss(ad, p, 0, CPU, units)(hyb, (x, None, torch.arange(4))).backward()
    grads = {k: q.log_T.grad for k, q in enumerate(p.twin.positions())}
    assert all(grads[k] is not None and grads[k].abs().sum() > 0 for k in keep)
    assert all(grads[k] is None for k in grads if k not in keep)
    assert hyb.raw.grad.abs().sum() > 0 and hyb.raw.grad.shape == (S, *units)
    f = H.HybridMethod(f"h_cvp2mc_at{i}_S{S}_c0_frozen")   # the cached prefix: the same loss, a gradient on eps only
    f._parts, f.teacher = probe._parts, m.teacher
    mean, var, rows = next(iter(f.data(ad, 0, CPU)[0]))
    xs = torch.stack([ad.pool(0)[int(r)][0] for r in rows])
    hf = f.hybrid(p, units, CPU, lr_eps=0.03)
    lf = f.loss(ad, p, 0, CPU, units)(hf, (mean, var, rows))
    torch.testing.assert_close(lf, m.loss(ad, p, 0, CPU, units)(hf, (xs, None, rows)), rtol=1e-5, atol=1e-6)
    for q in p.twin.positions():
        q.log_T.requires_grad_(False)
    lf.backward()
    assert hf.raw.grad.abs().sum() > 0 and hf.draw.chunk == S
    g_batched, batched = hf.raw.grad.clone(), hf.draw
    for draw, chunk in ((lambda k: batched(k), S), (batched, 1)):   # per draw (no .batched); batched one draw a call
        batched.chunk, hf.draw, hf.raw.grad = chunk, draw, None
        lp = f.loss(ad, p, 0, CPU, units)(hf, (mean, var, rows))
        lp.backward()
        torch.testing.assert_close(lp, lf, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(hf.raw.grad, g_batched, rtol=1e-5, atol=1e-8)


def test_fit_noise_keys_are_their_own():
    """The fit streams differ from every other config stream, so their keys (stream * SEED_STRIDE + index, index <
    SEED_STRIDE) never meet the teacher's, the test reference's or the MC-m curve's; the counter streams differ."""
    ids = [getattr(config, n) for n in vars(config) if n.endswith("_STREAM")]
    assert len(set(ids)) == len(ids)
    ours = {config.HYBRID_POOL_STREAM, config.HYBRID_FIT_STREAM, config.HYBRID_HOLD_STREAM, config.HYBRID_FIXED_STREAM}
    assert not ours & {config.TEACHER_STREAM, config.REF_STREAM, config.CURVE_STREAM}
    for j in range(3):
        for k in (0, 63, H.FIXED_STRIDE - 1):
            assert H.key(config.HYBRID_FIXED_STREAM, j * H.FIXED_STRIDE + k) // SEED_STRIDE == \
                config.HYBRID_FIXED_STREAM
    with pytest.raises(ValueError):
        H.key(config.HYBRID_FIT_STREAM, SEED_STRIDE)
    assert len(set(STREAMS.values())) == len(STREAMS)


@pytest.mark.slow
def test_the_score_step_writes_every_plan(ad, monkeypatch):
    """One fit and one forward of each output kind through resolve and score: a Gaussian, one point, draws."""
    monkeypatch.setattr(TwinMethod, "cfg", lambda self, *a, **k: dataclasses.replace(B.Method.cfg(self, *a, **k),
        n_epochs=1))
    i = H.HybridMethod("h_map2cvp_at0").parts(ad, 0, CPU).split.sites[SITE]
    names = [f"h_map2cvp_at{i}", f"h_cvp2map_at{i}_paper", f"h_cvp2mc_at{i}_S{S}_b0_paper"]
    methods = resolve(names, ad)
    cli.save_pt(B.fit_path(ad, 0, methods[0].name), methods[0].fit(ad, 0, CPU))
    SC.score(ad, 0, CPU, methods, "hybrid", False)
    rep = reports.load(ad.model, 0, "hybrid")
    assert set(names) <= set(rep["methods"])
    assert rep["methods"][names[1]]["point"] and rep["methods"][names[2]]["ed_draws"] == S
    assert all(r["flops_rel"] > 0 for n, r in rep["methods"].items() if n in names)


def test_ported_flop_tables_leave_out_the_hybrids():
    """A spec model's FLOP table holds its paper rows only; a hybrid row costs its own plan (HybridMethod.cost)."""
    port = {"methods": {"cvp": {"flops_rel": 2.0}}, "paper_methods": {"cvp": "cvp"}}
    assert SC.port_flops(port, ["cvp", "h_cvp2mc_at3_S4_c0", "h_map2mc_at3_S4_c0_frozen"])["relative_to_map"] == \
        {"cvp": 2.0}
