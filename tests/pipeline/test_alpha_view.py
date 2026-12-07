"""CPU: the alpha view (cvp.pipeline.views.alpha) on the fake adapter makes its changes: the
twin built from the posterior variances x alpha^2, the sampler at set_alpha(alpha), the fit rows as the pool,
every file in <dir>/alpha<a>/, and its short MC-m curve."""
import dataclasses
import json

import numpy as np
import pytest
import torch
from fake import CPU, FakeAdapter, FakeTwin, make_inputs

from cvp.evaluation import reports
from cvp.pipeline import capture, fitting as FIT, methods as M, run, score as SC, views
from cvp.pipeline.methods import base as B
from cvp.pipeline.views import alpha as AV


@pytest.mark.parametrize("posterior", ["ivon", "var_params"])
@pytest.mark.parametrize("alpha", [0.5, 0.7, 2.0])
def test_twin_and_sampler_match_alpha_sweep(tmp_path, posterior, alpha):
    ad = FakeAdapter(tmp_path, posterior=posterior)
    v = AV.view(ad, f"{alpha:g}")
    v.configure("cvp")
    got = v.build_twin(0, CPU, None).state_dict()
    net, post = ad.load(0, CPU)
    a2 = alpha * alpha   # alpha_sweep.install: the variance dict x a2 before the twin is built
    want = FakeTwin(net, {k: x * a2 for k, x in ad.variances(post).items()}, "quadrature").state_dict()
    assert got.keys() == want.keys()
    assert all(torch.equal(got[k], want[k]) for k in want)
    plain = ad.build_twin(0, CPU, None).state_dict()   # the adapter itself stays untempered
    unscaled = FakeTwin(net, ad.variances(post), "quadrature").state_dict()
    assert all(torch.equal(plain[k], unscaled[k]) for k in unscaled)
    s = ad.sampler(post, CPU)
    s.set_alpha(alpha)   # alpha_sweep.AlphaSampler
    assert torch.equal(v.sampler(post, CPU).sigma, s.sigma)


def test_pool_is_the_fit_rows_and_files_go_to_the_subdir(tmp_path):
    ad = FakeAdapter(tmp_path)
    ad.fit_n = 20
    v = AV.view(ad, "2")
    fit, hold = ad.fit_split(0)
    rows = np.sort(np.concatenate([fit, hold]))
    pool = v.pool(0)
    assert len(pool) == 20
    for i in (0, 7, 19):
        x, y, row = pool[i]
        assert row == i and torch.equal(x, ad.x[rows[i]]) and y == ad.y[rows[i]]
    vf, vh = v.fit_split(0)
    assert np.array_equal(rows[vf], fit) and np.array_equal(rows[vh], hold)
    assert v.view.name == "alpha2" and v.dir() == tmp_path / "alpha2" and ad.dir() == tmp_path
    assert v.teacher_path(0).parent == v.fit_path(0, "cvp").parent == tmp_path / "alpha2"


def test_curve_is_alpha_sweeps(tmp_path, monkeypatch):
    """The view's test capture draws alpha_sweep's short curve: its patch CAP.M_VALUES, CAP.CURVE_DRAWS = (1, 4, 16,
    32), 32 on the model's own curve stream, bit for bit (8, 8, 2 and 1 blocks), not the model's 256-draw curve."""
    got, want = (AV.view(FakeAdapter(tmp_path / d), "2") for d in ("view", "patched"))
    capture.test(got, 0, CPU)
    want.view = dataclasses.replace(want.view, curve=None)   # the model's own curve, patched as alpha_sweep did
    want.m_values = AV.CURVE[0]
    monkeypatch.setattr(capture, "CURVE_DRAWS", 32)
    capture.test(want, 0, CPU)
    for path in ("testref_path", "draws_path"):
        with np.load(getattr(got, path)(0)) as a, np.load(getattr(want, path)(0)) as b:
            assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files), path
    curve = json.loads(got.curve_path(0).read_text())
    assert curve["curve"] == json.loads(want.curve_path(0).read_text())["curve"] and curve["curve_draws"] == 32
    assert {m: r["n_blocks"] for m, r in curve["curve"].items()} == {"1": 8, "4": 8, "16": 2, "32": 1}


@pytest.mark.slow
def test_driver_on_the_view(tmp_path, monkeypatch):
    """capture, fit and score through the driver's functions on the view: every input and fit in <dir>/alpha2/, the
    report alpha2_seed0.json, MAP unchanged and CVP's spread wider than at alpha 1."""
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    monkeypatch.setattr(FIT, "TEMP_EPOCHS", 3)
    monkeypatch.setattr(B, "FIT_DIR", None)
    monkeypatch.setitem(reports.REPORT_DIRS, "fake_alpha", str(tmp_path))
    ad = FakeAdapter(tmp_path)
    ad.model, ad.m_values, ad.fit_n = "fake_alpha", (1, 2, 4, 8, 16), 20
    rows = {}
    for a in (None, "2"):
        v = ad if a is None else views.apply(ad, f"alpha:{a}")
        make_inputs(v)
        methods = M.resolve(["map", "cvp_k1", "streamlining"], v)
        run.fit(v, 0, CPU, methods, False)
        name = views.report_name(v, "report" if a else "rescore")   # make_inputs wrote a minimal THE report
        SC.score(v, 0, CPU, methods, name, False)
        rows[a] = reports.load(ad.model, 0, name)["methods"]
    sub = tmp_path / "alpha2"
    assert {p.name for p in sub.iterdir()} >= {"teacher_train_seed0_mc32.npz", "test_ref_seed0_mc32.npz",
        "test_ref_seed0_mc32_curve.json", "test_ref_seed0_mc32_draws.npz", "fit_streamlining_seed0.pt"}
    assert len(np.load(sub / "teacher_train_seed0_mc32.npz")["probs"]) == 20
    assert (tmp_path / "alpha2_seed0.json").exists()
    assert rows["2"]["map"]["acc"] == rows[None]["map"]["acc"]
    assert rows["2"]["cvp_k1"]["mi_absdiff"] != rows[None]["cvp_k1"]["mi_absdiff"]
