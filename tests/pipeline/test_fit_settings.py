"""CPU: the fit settings objective (kl_teacher / label_nll) and fit data (train_pool / val) of the fitted methods: the
name grammar (_obj-nll, _on-val), unchanged default names and signatures, a toy fit of each new setting on the fake
adapter, and the raise on a model without a held-out validation split."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fake import CPU, FakeAdapter, make_inputs

from cvp.evaluation import names, reports
from cvp.model_table import MODELS
from cvp.pipeline import capture, cli, fitting as FIT, methods as M, score as SC
from cvp.pipeline.methods import base as B

DEFAULT_NAMES = {   # method -> its fit-file stem on the fake adapter (fit_n 20), as before the settings
    "cvp": "cvp", "streamlining": "streamlining", "map_T": "map_T", "map_VS": "map_VS", "bdk": "bdk", "ledd": "ledd",
    "pend2": "pend2", "cvp_prenl": "cvp_prenl_n20_rr1113", "sl_layer": "sl_layer_n20_rr1113",
    "cvp_layer_offset": "cvp_layer_offset_n20_lr0.01", "cvp_n100": "cvp_n100", "pend2_n100": "pend2_n100_pf"}


class ValFake(FakeAdapter):
    """The fake adapter with a held-out validation split of 20 rows (other inputs, other labels)."""
    val_split = True
    m_values = (1, 2, 4, 8, 16)

    def val_images(self, seed):
        g = torch.Generator().manual_seed(7)
        return torch.utils.data.TensorDataset(torch.randn(20, 4, generator=g),
            torch.randint(0, self.n_classes, (20,), generator=g))


@pytest.fixture
def ad(tmp_path, monkeypatch):
    a = ValFake(tmp_path)
    a.model = "fake_settings"
    monkeypatch.setitem(reports.REPORT_DIRS, a.model, str(tmp_path))
    monkeypatch.setattr(B, "FIT_DIR", None)
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    for k, v in (("TEMP_EPOCHS", 3), ("LORA_EPOCHS", 3), ("ES_EVERY", 24), ("LORA_LRS", (1e-3,)), ("MAX_EXTEND", 0)):
        monkeypatch.setattr(FIT, k, v)
    make_inputs(a)
    return a


def test_default_names_and_signatures_stay(tmp_path):
    ad = FakeAdapter(tmp_path)
    ad.fit_n = 20
    for name, stem in DEFAULT_NAMES.items():
        a = M.method(name)
        assert (a.name, a.fit_name(ad, 0), a.fit_settings(), a.suffix()) == (name, stem, {}, ""), name
        assert "objective" not in a.settings and "fit_data" not in a.settings
    fit = {"lr": 0.01, "flags": [], "T": 1.3, "lbfgs_iters": 9}
    for name in ("cvp", "bdk", "map_T", "map_VS"):
        assert M.method(name).fit_sig(fit) == M.method(name).sig(fit)


def test_grammar_of_the_settings():
    a = M.method("cvp_prenl_n100_obj-nll_on-val")
    assert (a.objective, a.fit_data, a.fit_n, a.plain(), a.suffix()) == ("label_nll", "val", 100, "cvp_prenl",
        "_obj-nll_on-val")
    assert a.settings["objective"] == "label_nll" and a.needs == ()
    assert M.method("map_T_on-val").needs == ("test_ref", "val_teacher")
    assert M.method("bdk_obj-nll").fit_sig({"lr": 1e-3, "flags": []}) == [1e-3, [], {"objective": "label_nll",
        "fit_data": "train_pool"}]
    for key in ("cvp_obj-nll", "cvp_prenl_n20_rr1113_obj-nll_on-val", "map_VS_on-val", "bdk_n100_obj-nll"):
        assert names.method(key) == key and names.record(f"{key}_b0") == f"{key}_b0"
    for bad, why in (("ledd_obj-nll", "labels"), ("cvp_k1_on-val", "no fit"), ("cvp_obj-ce", "grammar"),
            ("mc4_T_on-val", "MC")):
        with pytest.raises(ValueError, match=why):
            M.method(bad)


def test_val_split_declared_by_the_table():
    assert MODELS["dtd_vitb16_ivon"].val_split and MODELS["resisc45_vitb16_last2_ivon"].val_split
    assert not any(MODELS[m].val_split for m in ("cifar10_vitsubtiny_ivon", "vqav2_vilt_ivon", "cifar10_resnet20_ivon"))
    ad = FakeAdapter(None)   # no validation split: the method raises, never falls back to the pool
    with pytest.raises(ValueError, match="validation split"):
        M.resolve(["cvp_on-val"], ad)
    with pytest.raises(ValueError, match="validation split"):
        M.method("map_T_on-val").adapter(ad)


def label_nll(q: torch.Tensor, y: torch.Tensor) -> float:
    return -q.gather(-1, y[:, None]).log().mean().item()


def test_label_objective_fits(ad):
    for name in ("map_T_obj-nll", "map_VS_obj-nll", "cvp_obj-nll", "streamlining_obj-nll", "bdk_obj-nll"):
        torch.manual_seed(0)
        rec = M.method(name).fit(ad, 0, CPU)
        cli.save_pt(B.fit_path(ad, 0, M.method(name).fit_name(ad, 0)), rec)
    t = torch.load(ad.fit_path(0, "map_T_obj-nll"), weights_only=False)
    assert t["objective"] == "label_nll" and t["teacher"] == "labels"
    fit_ids, _ = ad.fit_split(0)
    z = ad.load_map(0, CPU)(ad.x[fit_ids]).double()
    assert t["fit_kl"] == pytest.approx(label_nll(F.softmax(z / t["T"], -1), ad.y[fit_ids]), rel=1e-6)   # the NLL
    cvp = torch.load(ad.fit_path(0, "cvp_obj-nll"), weights_only=False)
    assert cvp["protocol"]["objective"] == "label_nll" and "input.teacher" not in cvp["provenance"]
    target = B.Labels(ad, 0, np.arange(ad.n), CPU)(torch.tensor([3, 0]))
    assert torch.equal(target, F.one_hot(ad.y[[3, 0]], ad.n_classes).float())


def test_val_fits_and_rows(ad):
    capture.teacher(ad.on_val(), 0, CPU)   # the val teacher of the kl_teacher methods (capture --steps val_teacher)
    assert ad.val_teacher_path(0).exists() and cli.input_path(ad, 0, "val_teacher") == ad.val_teacher_path(0)
    names_ = ("map_T_on-val", "cvp_on-val", "bdk_obj-nll_on-val", "cvp_prenl_on-val")
    methods = M.resolve(names_, ad)
    for a in methods:
        torch.manual_seed(0)
        cli.save_pt(B.fit_path(ad, 0, a.fit_name(ad, 0)), a.fit(ad, 0, CPU))
    assert methods[3].fit_name(ad, 0) == "cvp_prenl_nall_rr1113_on-val"
    t = torch.load(ad.fit_path(0, "map_T_on-val"), weights_only=False)
    assert t["fit_data"] == "val" and t["n_fit"] + t["n_holdout"] == 20 and t["teacher"] == ad.val_teacher_path(0).name
    SC.score(ad, 0, CPU, methods, "settings", False)
    rep = reports.load(ad.model, 0, "settings")
    assert rep["methods"]["cvp_on-val"]["fit_sig"][-1] == {"objective": "kl_teacher", "fit_data": "val"}
    assert rep["methods"]["bdk_obj-nll_on-val"]["fit_sig"][-1] == {"objective": "label_nll", "fit_data": "val"}


def test_kl_stop_rule_counts_only_the_kl_part():
    """A holdout loss H + KL whose KL falls by 1 % an epoch: the paper rule (0.1 % of the loss) stops at epoch 6 with
    its best there, the KL rule (es_offset H) runs to the cap."""
    w = torch.nn.Parameter(torch.zeros(1))
    model = torch.nn.Module()
    model.w = w
    loader = torch.utils.data.DataLoader(torch.zeros(4, 1), batch_size=4)
    nll = lambda m, b: 100.0 + 0.99 ** (m.w * 100).sum() * 1.0   # Adam lr 0.01: w + 0.01 a step, KL x 0.99 a step
    out = {}
    for off in (0.0, 100.0):
        with torch.no_grad():
            w.zero_()
        cfg = FIT.CalibConfig(device="cpu", lr=0.01, n_epochs=20, es_patience=5, sched_patience=None, es_offset=off,
            verbose=False)
        out[off] = FIT.calibrate(model, loader, nll, cfg, es_loader=loader)
    assert (out[0.0]["best_epoch"], out[0.0]["stopped_epoch"]) == (6, 6)
    assert out[100.0]["stopped_epoch"] == 20 and out[100.0]["hit_epoch_cap"]


def test_stop_kl_names_lr_and_offset(ad):
    """_stop-kl: its own fit file, the lr of the paper rule's fit (no new grid), the teacher's holdout entropy as the
    stop rule's zero; Proxy-EnD2 refuses it."""
    a = M.method("bdk_stop-kl")
    assert (a.stop, a.fit_name(ad, 0), a.paper_stop().name, a.fit_settings()["stop"]) == ("kl", "bdk_stop-kl", "bdk",
        "kl")
    with pytest.raises(FileNotFoundError, match="fit bdk first"):
        FIT.grid_fit(a, ad, 0, CPU)
    cli.save_pt(B.fit_path(ad, 0, "bdk"), FIT.grid_fit(M.method("bdk"), ad, 0, CPU))
    fit = FIT.grid_fit(M.method("bdk_stop-kl"), ad, 0, CPU)
    rec = fit["grid"][fit["lr"]]
    assert fit["lr"] == torch.load(B.fit_path(ad, 0, "bdk"), weights_only=False)["lr"] and len(fit["grid"]) == 1
    data = M.method("bdk").data(ad, 0, CPU)
    want = FIT.holdout_entropy(ad.head, FIT.Teacher(ad.teacher_path(0), CPU), data[1])
    assert rec["es_offset"] == pytest.approx(want) and want > 0
    cvp = M.method("cvp_stop-kl")
    assert FIT.grid_fit(cvp, ad, 0, CPU)["grid"][0.01]["es_offset"] == pytest.approx(want)
    with pytest.raises(ValueError, match="no KL stop rule"):
        M.method("pend2_stop-kl")
