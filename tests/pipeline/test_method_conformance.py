"""CPU: every registered method (the paper and mc groups, a grammar method, a toy placement and a toy logit-transform
member) on the fake adapter under the softmax, choice and sigmoid heads: fit, save, predict and one report through
cvp.pipeline.SC.score, whose reports.write_run checks every row for required(head). A method not built for a head raises
NotImplementedError at its fit. The fit budgets are shrunk (epoch caps 3, a 2-rung lr grid, one extension)."""
import numpy as np
import pytest
import torch
from fake import CPU, fake_model

from cvp.evaluation import names, reports
from cvp.pipeline import capture, cli, fitting as FIT, methods as M, score as SC
from cvp.pipeline.methods import base as B, mc
from cvp.pipeline.methods.point import LogitTransform
from cvp.pipeline.methods.twin import TwinMethod
from cvp.pipeline.placement import Placement

TOY = Placement(lambda s: s.kind != "logit", shape="channel", act="affine", name="toy")


class BiasShift(LogitTransform):
    """A toy member: z + b from b = 0, with an L2 penalty on b."""

    def init(self, k, dev):
        return [torch.zeros(k, dtype=torch.float64, device=dev, requires_grad=True)]

    def apply(self, params, z):
        return z + params[0]

    def n_params(self, k):
        return k

    def penalty(self, params):
        return 1e-3 * (params[0] ** 2).sum()


@pytest.fixture
def small(monkeypatch):
    for k, v in (("TEMP_EPOCHS", 3), ("LORA_EPOCHS", 3), ("ES_EVERY", 24), ("LORA_LRS", (1e-3, 3e-3)),
            ("MAX_EXTEND", 1)):
        monkeypatch.setattr(FIT, k, v)
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    monkeypatch.setattr(B, "FIT_DIR", None)


@pytest.mark.parametrize("head", [h if h == "softmax" else pytest.param(h, marks=pytest.mark.slow)
    for h in reports.HEADS])
def test_every_method_fits_predicts_and_writes(head, tmp_path, monkeypatch, small):
    ad = fake_model(tmp_path / head, head, monkeypatch, f"fake_{head}")
    methods = M.resolve(["paper", "mc", "cvp_prenl"], ad) + [TwinMethod("cvp_toy", "cvp", TOY), BiasShift("map_bias")]
    ok = []
    for method in methods:
        if method.fitted and head not in method.fit_heads:
            with pytest.raises(NotImplementedError):
                method.fit(ad, 0, CPU)
            continue
        torch.manual_seed(0)
        rec = method.fit(ad, 0, CPU)
        assert (rec is not None) == method.fitted, method.name
        if rec is not None:
            cli.save_pt(B.fit_path(ad, 0, method.fit_name(ad, 0)), rec)
        ok.append(method)
    assert {a.name for a in ok} >= {"map", "map_T", "map_VS", "map_bias", "cvp_k1", "streamlining_k1"}
    SC.score(ad, 0, CPU, ok, "conf", False)   # reports.write_run: every row holds required(head)
    rep = reports.load(ad.model, 0, "conf")
    assert list(rep["methods"]) == [o for a in ok for o in a.outputs]
    for o, row in rep["methods"].items():
        reports.check_row(row, o, reports.required(head))
    with np.load(reports.predictions_path(ad.model, 0, "conf")) as z:
        assert {"map/kl", "reference/kl"} <= set(z.files)
    if head != "sigmoid":
        toy = torch.load(B.fit_path(ad, 0, "cvp_toy"), weights_only=False)["state"]
        assert toy[0].shape == toy[1].shape == (2, 6) and toy[2].shape == (1,)
        assert rep["methods"]["mc2"]["blocks_m"] == 8 and rep["methods"]["mc1_T"]["mi_pearson"] is None
        assert {"mc2_b7/kl", "mc16_alpha_b0/mi"} <= set(np.load(reports.predictions_path(ad.model, 0, "conf")).files)
        for o, r in ((o, r) for o, r in rep["methods"].items() if o.startswith("mc")):   # the MC-m block protocol
            nb = mc.n_blocks(r["m"], "alpha" if o.endswith("_alpha") else None)   # alpha: ALPHA_BLOCKS
            assert r["blocks_m"] == nb == len(r["blocks"]) and r["flops_rel"] == r["m"]
            assert r["point"] == (r["m"] == 1) and (r["mi_pearson"] is None) == (r["m"] == 1)
            assert r["kl_to_mc"] == pytest.approx(np.mean([b["kl_to_mc"] for b in r["blocks"]]))
        assert rep["methods"]["mc2_alpha"]["check_alpha1_vs_T1"] < 1e-12
        assert rep["methods"]["mc4_T"]["fit_kl"] <= rep["methods"]["mc4_T"]["fit_kl_T1"] + 1e-12
    bias = torch.load(B.fit_path(ad, 0, "map_bias"), weights_only=False)
    assert bias["stats"]["fit_kl"] <= bias["stats"]["fit_kl_identity"] + 1e-6 and bias["n_params"] == ad.n_classes


def test_grammar():
    from cvp.pipeline import adapters
    ad = adapters.get("cifar10_resnet20_ivon")
    got = {a.name: (type(a).__name__, getattr(a, "rules", None), getattr(a, "placement", None), a.fit_n, a.outputs)
        for a in M.resolve(["cvp", "cvp_n1000", "streamlining", "cvp_prenl", "act_layer", "cvp_layer_offset",
            "bdk_n300", "mc4_T", "mc4_alpha"], ad)}
    assert got == {"cvp": ("TwinMethod", "cvp", "cvp_placement", None, ("cvp",)),
        "cvp_n1000": ("TwinMethod", "cvp", "cvp_placement", 1000, ("cvp_n1000",)),
        "streamlining": ("TwinMethod", "streamlining", "logit", None, ("streamlining",)),
        "cvp_prenl": ("TwinMethod", "cvp", "prenl", None, ("cvp_prenl",)),
        "act_layer": ("TwinMethod", "act", "cvp_placement", None, ("act_layer",)),
        "cvp_layer_offset": ("TwinMethod", "cvp", "layer_offset", None, ("cvp_layer_offset",)),
        "bdk_n300": ("StudentMethod", None, None, 300, ("bdk_n300",)),
        "mc4_T": ("MCMethod", None, None, None, ("mc4", "mc4_T")),
        "mc4_alpha": ("MCMethod", None, None, None, ("mc4_alpha",))}
    vilt = adapters.get("vqav2_vilt_ivon")
    assert [a.name for a in M.resolve(["paper"], vilt)] == list(vilt.methods)
    for bad in ("cvp_k1_n100", "foo", "cvp_xyz"):
        with pytest.raises(ValueError):
            M.method(bad)


# ── a logit map (T, VS) on CVP and Streamlining: afterwards (point.py) and jointly (twin.py) ─────────────────────────
MAPPED = tuple(f"{b}_{m}{j}" for b in ("cvp", "streamlining") for m in ("T", "VS") for j in ("", "joint", "adam"))


def fit_save(ad, method) -> dict:
    torch.manual_seed(0)
    rec = method.fit(ad, 0, CPU)
    cli.save_pt(B.fit_path(ad, 0, method.fit_name(ad, 0)), rec)
    return rec


def test_mapped_names():
    for n in MAPPED:
        a = M.method(n)
        assert names.method(n) == n and a.name == n
        base = a.base if isinstance(a, LogitTransform) else M.method(n.split("_")[0])
        assert a.cost_key == base.rules
        assert isinstance(a, TwinMethod) == (n.endswith("adam") or n.startswith("cvp_") and n.endswith("joint"))
    assert type(M.method("cvp_VS")).__name__ == "VectorScale" and M.method("streamlining_T").base.cached
    assert type(M.method("cvp_Tjoint").logit_map).__name__ == "TempScale" and M.method("cvp_Tjoint").cap_key == "cvp"
    assert M.method("cvp_VSadam").after.name == "cvp" and M.method("cvp_VSadam").cached
    assert M.method("streamlining_VSjoint").joint and not M.method("streamlining_VS").joint
    assert M.method("streamlining_VSjoint").warm == "streamlining_VS" and M.method("streamlining_Tjoint").warm == \
        "streamlining_T"
    assert names.method("cvp_refit") == "cvp_refit" and M.method("cvp_refit").settings == M.method("cvp").settings
    for bad in ("cvp_T_n1000", "cvp_Tj", "map_Tjoint", "cvp_k1_T", "cvp_VS_n100", "cvp_vs"):
        with pytest.raises(ValueError):
            M.method(bad)


@pytest.mark.parametrize("base", ["cvp", "streamlining"])
def test_identity_map_is_the_base(tmp_path, monkeypatch, small, base):
    """T = 1, or w = 1 and b = 0, afterwards (L-BFGS or Adam) or jointly: the base's predictive, MI and logit
    Gaussian, exactly."""
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_map")
    b = M.method(base)
    fit = fit_save(ad, b)
    with np.load(ad.testref_path(0)) as z:
        ctx = B.Context(ad, 0, CPU, torch.as_tensor(z["map_probs"]), z["question_id"], z["labels"])
    base_row = b.predict(ad, 0, fit, ctx)[base]
    after = {"T": {"T": 1.0}, "VS": {"w": torch.ones(5, dtype=torch.float64), "b": torch.zeros(5, dtype=torch.float64),
        "lbfgs_iters": 0, "stats": {}}}
    k1 = M.method(f"{base}_k1").predict(ad, 0, None, ctx)[f"{base}_k1"]
    for m in ("T", "VS"):
        adam = M.method(f"{base}_{m}adam")
        mapped = fit | {"state": {"scales": fit["state"], "map": adam.logit_map.init(5, "cpu")}}
        joint = mapped if base == "cvp" else after[m] | {"log_kappa": 0.0}   # streamlining: L-BFGS from kappa = 1
        for name, f in ((f"{base}_{m}", after[m]), (f"{base}_{m}joint", joint), (adam.name, mapped)):
            want = k1 if name == f"streamlining_{m}joint" else base_row
            got = M.method(name).predict(ad, 0, f, ctx)[name]
            assert torch.equal(got.q, want.q) and torch.equal(got.mi, want.mi), name
            assert torch.equal(got.spec["mu"], want.spec["mu"]) and torch.equal(got.spec["var"], want.spec["var"])
            assert got.extra.get("T", got.extra.get("w_mean")) == 1.0


@pytest.mark.parametrize("m", ["T", "VS"])
@pytest.mark.parametrize("base", ["cvp"])
def test_joint_with_the_map_frozen_is_the_base_fit(tmp_path, monkeypatch, small, base, m):
    """A joint fit with its map frozen at the identity runs the base's protocol: the same scales, holdout and epochs."""
    from cvp.pipeline.methods import twin

    class Frozen(twin.LogitMap):
        def __init__(self, *a):
            super().__init__(*a)
            self.requires_grad_(False)
    monkeypatch.setattr(twin, "LogitMap", Frozen)
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_map")
    want = fit_save(ad, M.method(base))
    got = fit_save(ad, M.method(f"{base}_{m}joint"))
    for p, p0 in zip(got["state"]["map"], M.method(f"{base}_{m}joint").logit_map.init(5, "cpu")):
        assert torch.equal(p, p0.float())
    assert got["lr"] == want["lr"] == 0.01 and got["state"]["scales"].keys() == want["state"].keys()
    for k, v in want["state"].items():
        assert torch.equal(got["state"]["scales"][k], v), k
    keys = ("best_epoch", "stopped_epoch", "max_epochs", "best_holdout_nll")
    assert {k: got["grid"][0.01][k] for k in keys} == {k: want["grid"][0.01][k] for k in keys}


@pytest.mark.parametrize("head", ["softmax", pytest.param("sigmoid", marks=pytest.mark.slow)])
def test_mapped_fit_and_score(tmp_path, monkeypatch, small, head):
    """Every mapped method fits (afterwards after its base) and scores into one report at its base's cost, under the
    softmax and the sigmoid head; a Streamlining joint L-BFGS fit is no worse than its afterwards fit; cvp_refit
    repeats the cvp fit."""
    ad = fake_model(tmp_path / "m", head, monkeypatch, f"fake_map_{head}")
    methods = M.resolve(["cvp", "streamlining", *MAPPED, "cvp_refit"], ad)
    recs = {}
    for method in methods:
        rec = recs[method.name] = fit_save(ad, method)
        if method.name.endswith("_VS"):
            s = rec["stats"]
            assert s["n_params"] == 2 * ad.n_classes and s["fit_kl"] <= s["fit_kl_map"]
            assert s["lbfgs_iters"] < FIT.LBFGS_IT
        if method.name.endswith("_T"):
            assert rec["fit_kl"] <= rec["fit_kl_T1"]
    for k, v in recs["cvp"]["state"].items():
        assert torch.equal(recs["cvp_refit"]["state"][k], v)
    assert recs["streamlining_Tjoint"]["fit_kl"] <= recs["streamlining_T"]["fit_kl"] + 1e-12
    assert recs["streamlining_VSjoint"]["stats"]["fit_kl"] <= recs["streamlining_VS"]["stats"]["fit_kl"] + 1e-12
    SC.score(ad, 0, CPU, methods, "mapped", False)
    rows = reports.load(ad.model, 0, "mapped")["methods"]
    for n in MAPPED:
        reports.check_row(rows[n], n, reports.required(head))
        assert rows[n]["flops_rel"] == rows[n.split("_")[0]]["flops_rel"]
        assert rows[n]["T"] > 0 if "_T" in n else rows[n]["w_min"] < rows[n]["w_max"]
