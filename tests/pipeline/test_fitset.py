"""CPU: the parts of the fit-set study. The test halves are disjoint, cover the test rows and repeat; a hybrid's _n<N>
fits on the rows of cvp_n<N>; the fit data testa fits on half A against the test reference (RefTeacher: NaN outside
the fit rows) and scores only on the view half:b, whose files hold half B's rows; reports.half_b_only refuses a half-A
row in any other report."""
import json

import numpy as np
import pytest
import torch
from fake import CPU, FakeAdapter, make_inputs

from cvp.evaluation import names, reports
from cvp.pipeline import capture, cli, fitting as FIT, methods as M, score as SC, views
from cvp.pipeline.adapters.base import halve_test
from cvp.pipeline.methods import base as B, hybrid as H
from cvp.pipeline.views import half


@pytest.fixture
def ad(tmp_path, monkeypatch):
    a = FakeAdapter(tmp_path)
    a.model, a.fit_n, a.m_values = "fake_fitset", 20, (1, 2, 4, 8, 16)
    monkeypatch.setitem(reports.REPORT_DIRS, a.model, str(tmp_path))
    monkeypatch.setattr(B, "FIT_DIR", None)
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    for k, v in (("TEMP_EPOCHS", 3), ("ES_EVERY", 24)):
        monkeypatch.setattr(FIT, k, v)
    make_inputs(a)
    return a


def test_the_halves_split_the_test_rows():
    a, b = halve_test(101)
    assert (len(a), len(b)) == (50, 51) and not np.intersect1d(a, b).size
    assert np.array_equal(np.union1d(a, b), np.arange(101))
    assert all(np.array_equal(x, y) for x, y in zip((a, b), halve_test(101)))


def test_half_a_rows_only_in_half_b_reports():
    for name in ("report", "report_frozen", "budget", "hybrid", "fitset", "rescore"):
        with pytest.raises(ValueError):
            reports.half_b_only("m", 0, ["cvp_n10_on-testa"], name)
    reports.half_b_only("m", 0, ["cvp_n10_on-testa"], f"fitset_{reports.HALF_B}")
    reports.half_b_only("m", 0, ["cvp"], "report")


def test_hybrid_budget_takes_the_rows_of_cvp(tmp_path):
    ad = FakeAdapter(tmp_path)
    ad.fit_n = 20
    a = M.method("h_cvp2mc_at1_S3_c0_elr0.01_n10_on-testa")
    assert (a.fit_n, a.fit_data, a.lr, a.needs) == (10, "testa", 0.01, ("test_ref",))
    assert names.method(a.name) == a.name and a.plain() == "h_cvp2mc_at1_S3_c0_elr0.01"
    h, c = M.method("h_cvp2mc_at1_S3_c0_n10"), M.method("cvp_n10")
    assert all(np.array_equal(x, y) for x, y in zip(h.split(h.adapter(ad), 0), c.split(c.adapter(ad), 0)))
    assert h.cap(ad) == c.cap(ad) == 2 * FIT.TEMP_EPOCHS
    with pytest.raises(ValueError):
        H.HybridMethod("h_cvp2mc_at1_S3_b0_n10_paper")


def test_testa_fits_on_half_a_and_scores_on_half_b(ad):
    a = M.resolve(["cvp_n10_on-testa"], ad)[0]
    fit_ids, hold_ids = a.split(a.adapter(ad), 0)
    half_a, half_b = halve_test(ad.n)
    assert np.isin(np.concatenate([fit_ids, hold_ids]), half_a).all() and len(fit_ids) == 8
    target = B.fit_target(a, a.adapter(ad), 0, CPU)
    assert torch.isnan(target(torch.as_tensor(half_b))).all() and not torch.isnan(target(torch.as_tensor(fit_ids))).any()
    torch.manual_seed(0)
    fit = a.fit(ad, 0, CPU)
    assert fit["teacher"] == ad.testref_path(0).name and fit["size"] == 10
    cli.save_pt(B.fit_path(ad, 0, a.fit_name(ad, 0)), fit)
    with pytest.raises(ValueError):
        SC.score(ad, 0, CPU, [a], "fitset", False)
    half.write(ad, 0)
    v = views.apply(ad, "half:b")
    with np.load(v.testref_path(0)) as z, np.load(ad.testref_path(0)) as full:
        assert np.array_equal(z["question_id"], half_b) and np.array_equal(z["mean_probs"], full["mean_probs"][half_b])
    assert json.loads((v.testref_path(0).parent / "halves_seed0.json").read_text())["b"] == half_b.tolist()
    SC.score(v, 0, CPU, M.resolve(["cvp_n10_on-testa", "cvp"], v), views.report_name(v, "fitset"), False)
    rep = reports.load(ad.model, 0, f"fitset_{reports.HALF_B}")
    assert rep["n_test"] == len(half_b) and rep["labelled"] is False
    assert rep["methods"]["cvp_n10_on-testa"]["fit_sig"][-1] == {"objective": "kl_teacher", "fit_data": "testa"}
    half.write(ad, 0)   # an existing view folder with today's halves stays
