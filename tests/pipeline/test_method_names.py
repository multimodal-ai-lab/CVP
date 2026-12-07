"""CPU: the rule-ablation methods of the grammar. One method of each kind of the ablation (SAMPLE below; under their new
names, cvp.evaluation.names.method) resolves to the oracle tables' rule set (rules_of), fit kind (KIND: no fit / cached logit
moments / through the twin) and scale mode (TEMP_MODE, the CNN twins' legacy mode; its new name names.PLACEMENT);
every rule set x placement of the abl group builds and propagates on a random-init converted ResNet-20 twin; ResNet-50's rule
sets are the CNNs'; the protocol's fit-file names, the legacy adoption and the cap rule's refit on the fake adapter."""
from types import SimpleNamespace

import pytest
import torch
from fake import CPU, FakeAdapter, fake_model
from twin_fixtures import build, convert

from cvp.evaluation import names, reports
from cvp.model_table import MODELS
from cvp.models.cvp.config import ActivationMethod, FinalSoftmaxApproximation, LayerNormMethod
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import cli, fitting as FIT, methods as M, placement as P
from cvp.pipeline.adapters import cnn as C, rn50 as RN50
from cvp.pipeline.convert import place_scales
from cvp.pipeline.methods import base as B
from cvp.pipeline.methods.twin import LR

# ── the oracle: each ablation method's fit kind, twin mode and rule set, as the CNN fits ran them ─────────────────────
KIND = {"cvp_pos": "temp", "cvp_chan": "temp", "cvp_logit": "temp", "sl_logit": "logit", "lora": "lora",
    "ledd": "lora", "dirof": "lora", "sl_pos": "temp", "act_pos": "temp", "norm_pos": "temp", "out_pos": "temp",
    "cvp_pos_add": "temp", "act_logit": "logit", "norm_logit": "logit", "out_logit": "logit",
    "noact_pos": "temp", "nonorm_pos": "temp", "noout_pos": "temp", "noact_logit": "logit", "nonorm_logit": "logit",
    "noout_logit": "logit", "cvp_pos_affine": "temp", "cvp_pos_affstd": "temp", "cvp_block": "temp", "cvp_all": "temp",
    "cvp_layer": "temp", "cvp_layer_noattn": "temp"}
TEMP_MODE = {"cvp_pos": "position", "cvp_chan": "channel", "cvp_logit": "logit", "sl_pos": "position",
    "act_pos": "position", "norm_pos": "position", "out_pos": "position", "cvp_pos_add": "offset",
    "noact_pos": "position", "nonorm_pos": "position", "noout_pos": "position",
    "cvp_pos_affine": "affine", "cvp_pos_affstd": "affstd", "cvp_block": "block", "cvp_all": "all",
    "cvp_layer": "layer", "cvp_layer_noattn": "layer_noattn"}   # method -> twin mode
# the rule ablation at the "every layer" standard: <rules>_layer, the ViTs without the attention-context site (a CNN
# twin has none, so "layer_noattn" is "layer" there)
RULE_LAYER_METHODS = tuple(f"{r}_layer" for r in ("sl", "act", "norm", "out", "noact", "nonorm", "noout"))
# tab:scale_offset at the every-layer standard: offset / affine / affstd at the layer sites (CNN twins only)
LAYER_OFFSET_METHODS = {"cvp_layer_add": "layer_offset", "cvp_layer_affine": "layer_affine",
    "cvp_layer_affstd": "layer_affstd"}
KIND |= dict.fromkeys(LAYER_OFFSET_METHODS, "temp")
TEMP_MODE |= LAYER_OFFSET_METHODS
KIND |= dict.fromkeys(RULE_LAYER_METHODS, "temp")
TEMP_MODE |= dict.fromkeys(RULE_LAYER_METHODS, "layer_noattn")
# the attention ablation (ViT twins only): CVP's rules with another attention strategy
# (vit_set.RULES att*), at no fit (<rules>_t1, scored only), one logit scalar and every layer
ATTN_RULES = ("attdet", "attdelta", "attprobit", "attprobitd", "attqlin")
ATTN_METHODS = tuple(f"{r}_{lv}" for r in ATTN_RULES for lv in ("t1", "logit", "layer"))
KIND |= {f"{r}_logit": "logit" for r in ATTN_RULES} | {f"{r}_layer": "temp" for r in ATTN_RULES}
TEMP_MODE |= {f"{r}_layer": "layer_noattn" for r in ATTN_RULES}
# + one score-variance scale per block for the rules that propagate a score variance (<r>_layers), ViT twins'
# 12n + 4 layout
ATTN_S_METHODS = tuple(f"{r}_layers" for r in ("attdelta", "attprobit", "attprobitd"))
ATTN_METHODS += ATTN_S_METHODS
KIND |= dict.fromkeys(ATTN_S_METHODS, "temp")
TEMP_MODE |= dict.fromkeys(ATTN_S_METHODS, "layer_noattn_s")
RULE_KEYS = {"cvp": "cvp", "sl": "streamlining", "act": "act", "norm": "norm", "out": "out", "noact": "noact",
    "nonorm": "nonorm", "noout": "noout"} | {r: r for r in ATTN_RULES}   # method prefix -> rule set


def rules_of(method: str) -> str:
    """The rule set (adapters/cnn.py RULES / vit_set.RULES) of a variance-propagating method <prefix>_<...>."""
    return RULE_KEYS[method.split("_")[0]]



NOT_PORTED = ATTN_S_METHODS   # TEMP_MODE layer_noattn_s: the ViT's 12n + 4 score-variance layout, no placement
VIT_NAMES = {"cvp_layer": "cvp_all_sites"}   # oracle method -> its grammar name on a ViT: the old ViT cvp_layer kept
#                                              the attention-context site; the grammar's cvp_layer is the paper mode


def placement_name(method, cvp_placement: str) -> str | None:
    p = method.scales(SimpleNamespace(cvp_placement=cvp_placement))
    return None if p is None else p.name


SAMPLE = (*(f"{r}_{lv}" for r in ("sl", "cvp") for lv in ("t1", "logit", "pos")), "act_pos", "norm_logit",
    "noout_t1", "cvp_pos_add", "cvp_block", "cvp_layer_noattn", RULE_LAYER_METHODS[0], ATTN_METHODS[0],
    ATTN_METHODS[-4], next(iter(LAYER_OFFSET_METHODS)))   # one method of each kind


@pytest.mark.parametrize("name", [a for a in SAMPLE if a not in NOT_PORTED])
def test_grammar_matches_the_oracle(name):
    a = M.method(names.method(name))
    assert a.rules == rules_of(name)
    kind = KIND.get(name)
    assert a.fitted == (kind is not None)
    assert a.cached == (kind == "logit")
    if kind != "temp":
        return
    legacy = names.PLACEMENT.get(TEMP_MODE[name], TEMP_MODE[name])
    cnn = lambda m: "all_sites" if m == "layer_noattn" else m   # a CNN has no attention site
    assert cnn(placement_name(a, MODELS["cifar10_resnet20_ivon"].cvp_placement)) == cnn(legacy)
    vit = MODELS["cifar100_vitti4_ivon"].cvp_placement
    assert placement_name(M.method(names.method(VIT_NAMES.get(name, name))), vit) == legacy


def test_all_sites():
    """all_sites is every site of the ViT's 11n + 4 layout, the attention context included; base is the 5n + 2 base
    layout; cvp_layer is the adapter's paper mode (the ViT's layer_noattn), the same as cvp_all_sites on a CNN."""
    sites = P.vit_sites(2, "11n+4")
    vit, cnn = (SimpleNamespace(cvp_placement=MODELS[m].cvp_placement)
        for m in ("cifar100_vitti4_ivon", "cifar10_resnet20_ivon"))
    every = M.method("cvp_all_sites").scales(vit)
    assert P.mask(sites, every) == [True] * len(sites) and any(s.kind == "attn_ctx" for s in sites)
    assert P.mask(sites, M.method("cvp_base").scales(vit)) == [True] * 12   # 5n + 2
    assert M.method("cvp_layer").scales(vit).name == "layer_noattn"
    assert M.method("cvp_layer").scales(cnn) is M.method("cvp_all_sites").scales(cnn) is P.PLACEMENTS["all_sites"]
    assert M.method("cvp_all_sites").tag == M.method("cvp_layer").tag == "_rr1113"


@pytest.mark.parametrize("model, adopted", [("cifar100_vitti4_ivon", False), ("cifar100_vits4_ivon", True)])
def test_vit_legacy_fits(model, adopted):
    """The old ablation's ViT fits fit_cvp_layer_seed0.pt (every site, the attention context included) belong to
    cvp_all_sites, never to cvp_layer (the paper mode, whose legacy file is fit_cvp_layer_noattn_seed0.pt). ViT-S/4's
    is the method's protocol (lr 0.01, cap 50, N = 10k) and adopted; ViT-Ti/4's ran at its seed-0 grid winner lr 0.03:
    another protocol, so cvp_all_sites fits its own file."""
    from cvp.pipeline import adapters
    ad = adapters.get(model)
    if B.load_fit(ad, 0, "cvp_layer") is None:
        pytest.skip(f"no stored fits of {model}")
    a = M.method("cvp_all_sites")
    for method, legacy in ((a, "cvp_layer"), (M.method("cvp_layer"), "cvp_layer_noattn")):   # trained scales = the mask
        trained = (B.load_fit(ad, 0, legacy)["state"]["log_T"] != 0).tolist()
        assert trained == P.mask(ad.sites(0), method.scales(ad)), legacy
    assert B.load_fit(ad, 0, "cvp_layer")["lr"] == (LR if adopted else 0.03)
    assert a.legacy(ad) == "cvp_layer" and M.method("cvp_layer").legacy(ad) == "cvp_layer_noattn"
    assert a.fit_name(ad, 0) == ("cvp_layer" if adopted else "cvp_all_sites_n10000_rr1113")
    assert M.method("cvp_layer").fit_name(ad, 0) == "cvp_layer_n10000_rr1113"


@pytest.mark.parametrize("name", NOT_PORTED + ("streamlining_layer", "sl", "cvp_pos", "act_t1"))
def test_grammar_refuses(name):
    with pytest.raises(ValueError):
        M.method(name)


def test_protocols():
    for name in ("act_layer", "act_logit", "cvp_logit", "sl_layer", "cvp_block", "cvp_prenl_chan", "cvp_prenl_offset"):
        a = M.method(name)
        assert (a.tag, a.cap_rule) == ("_rr1113", True), name
    for name in ("cvp_layer_offset", "cvp_layer_affine", "cvp_layer_affstd"):
        assert (M.method(name).tag, M.method(name).cap_rule) == ("_lr0.01", False)
    for name in ("cvp", "streamlining", "cvp_k1", "act_k1"):
        assert M.method(name).tag is None


def test_abl_group():
    ad = SimpleNamespace(model="m", methods=reports.PAPER_METHODS, cvp_placement="all_sites", map_sets=tuple(C.RULES),
        scale_acts=P.ACTS)
    got = [a.name for a in M.resolve(["abl"], ad)]
    assert got == list(M.ABL_GROUP) and len(got) == 25   # 22 rows + 3 offsets on a CNN
    rn = SimpleNamespace(model="rn", methods=reports.PAPER_METHODS, cvp_placement="all_sites",
        map_sets=RN50.RN50Adapter.map_sets, scale_acts=("scale",))
    assert [a.name for a in M.resolve(["abl"], rn)] == list(M.ABL_GROUP[:-3])
    with pytest.raises(ValueError):
        M.resolve(["cvp_layer_offset"], rn)
    with pytest.raises(ValueError):
        M.resolve(["act_layer"], SimpleNamespace(model="f", methods=(), cvp_placement="all_sites", map_sets=("cvp",),
            scale_acts=("scale",)))
    with pytest.raises(ValueError, match="old name: 'cvp_prenl'"):
        M.resolve(["cvp_pos"], ad)


def test_rn50_rules_are_the_cnns():
    frn = {"mf": LayerNormMethod.MF, "linear": LayerNormMethod.STREAMLINED}
    tlu = {RN50.TLU_RULE: ActivationMethod.SHIFT, "delta": ActivationMethod.DELTA}
    out = {"sampling": FinalSoftmaxApproximation.SAMPLING, "probit": FinalSoftmaxApproximation.PROBIT}
    assert set(RN50.RULES) == set(C.RULES)
    for r, (n, t, o) in RN50.RULES.items():
        assert (tlu[t], frn[n], out[o]) == C.RULES[r], r


@pytest.fixture(scope="module")
def resnet20():
    net, vd, x, _ = build("resnet20")
    return net, vd, x


@pytest.mark.parametrize("rules", tuple(C.RULES))
def test_rules_x_placements_compile(rules, resnet20, keep_config):
    net, vd, x0 = resnet20
    C.configure(rules, 16)
    x = ParamPair.from_mean(torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0)))
    methods = [M.method(n) for n in M.ABL_GROUP if n.endswith(("_logit", "_layer", "_block", "_chan", "_layer_offset",
        "_layer_affine", "_layer_affstd"))]
    cnn = SimpleNamespace(cvp_placement="all_sites")
    for p in {a.scales(cnn).name: a.scales(cnn) for a in methods}.values():
        twin = place_scales(convert("resnet20", net, vd, x0), p)
        with torch.no_grad():
            out = twin.eval()(x.mean)
        assert out.mean.shape == (2, 10) and torch.isfinite(out.mean).all() and (out.var >= 0).all(), p.name
        assert twin.n_temperatures() > 0


# ── the protocol's file names and the cap rule (fake adapter) ────────────────

def fake(tmp_path, monkeypatch) -> FakeAdapter:
    monkeypatch.setattr(B, "FIT_DIR", None)
    for k, v in (("TEMP_EPOCHS", 3), ("ES_EVERY", 24)):
        monkeypatch.setattr(FIT, k, v)
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_rules")
    ad.fit_n = 20
    return ad


def record(lr=LR, cap=3, best=1, stopped=2, fit_n=20) -> dict:
    return {"lr": lr, "flags": [], "fit_n": fit_n, "state": {}, "grid": {lr: {"max_epochs": cap, "best_epoch": best,
        "stopped_epoch": stopped, "hit_epoch_cap": stopped >= cap}}}


def test_fit_names(tmp_path, monkeypatch):
    ad = fake(tmp_path, monkeypatch)
    a = M.method("cvp_prenl")
    assert a.fit_name(ad, 0) == "cvp_prenl_n20_rr1113"
    cli.save_pt(B.fit_path(ad, 0, "cvp_prenl"), record(lr=0.03))   # another protocol: not adopted
    assert a.fit_name(ad, 0) == "cvp_prenl_n20_rr1113"
    cli.save_pt(B.fit_path(ad, 0, "cvp_prenl"), record())          # the same protocol: adopted as it is
    assert a.fit_name(ad, 0) == "cvp_prenl"
    cli.save_pt(B.fit_path(ad, 0, "cvp_prenl_n20_rr1113"), record(best=3, stopped=3))   # late at the cap
    assert a.fit_name(ad, 0) == "cvp_prenl_n20_rr1113x2"
    cli.save_pt(B.fit_path(ad, 0, "cvp_prenl_n20_rr1113"), record(best=1, stopped=2))
    assert a.fit_name(ad, 0) == "cvp_prenl_n20_rr1113"
    assert M.method("cvp_layer_offset").fit_name(ad, 0) == "cvp_layer_offset_n20_lr0.01"


def test_cap_rule_refits(tmp_path, monkeypatch):
    """A fit that stops at a 1-epoch cap is late: the first fit and the refit at 2 epochs are both saved, the method's
    fit is the refit, and a second call fits nothing."""
    ad = fake(tmp_path, monkeypatch)
    ad.epoch_caps = {"cvp_prenl": 1}
    a = M.method("cvp_prenl")
    torch.manual_seed(0)
    rec = a.fit(ad, 0, CPU)
    first = torch.load(B.fit_path(ad, 0, "cvp_prenl_n20_rr1113"), weights_only=False)
    assert first["grid"][LR]["max_epochs"] == 1 and first["grid"][LR]["hit_epoch_cap"]
    assert rec["grid"][LR]["max_epochs"] == 2 and rec["protocol"]["cap_rule_refit"]
    assert a.fit_name(ad, 0) == "cvp_prenl_n20_rr1113x2"
    cli.save_pt(B.fit_path(ad, 0, a.fit_name(ad, 0)), rec)
    assert a.fit(ad, 0, CPU) is None
