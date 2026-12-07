"""The OOD view (cvp.pipeline.views.ood).

CPU, fake adapter: an unlabelled view runs capture's test step (its reference stream, its folder, no MC-m curve) and
the driver's score step into an unlabelled report without a curve, with the base dir's saved fits (no refit); a
labelled view on the model's own test set redraws the plain capture bit for bit, and leaving the curve out leaves the
reference and its draws unchanged.
"""
import json

import numpy as np
import torch
from fake import CPU
from test_method_conformance import fake_model, small  # noqa: F401  (small: the shrunk fit budgets, a fixture)
from torch.utils.data import TensorDataset

from cvp.evaluation import reports
from cvp.pipeline import capture, cli, methods as M, run, score as SC, views

METHODS = ("map", "map_T", "cvp", "cvp_k1", "streamlining", "streamlining_k1")


def test_labelled_view_of_the_own_test_set_redraws_the_capture(tmp_path, monkeypatch, small):  # noqa: F811
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_view")
    v = views.derive(ad, views.View("same", True, capture.REF_STREAM))
    capture.test(v, 0, CPU)
    assert v.testref_path(0) == tmp_path / "m" / "same" / ad.testref_path(0).name
    assert v.fit_path(0, "cvp") == ad.fit_path(0, "cvp") and views.report_name(v, "report") == "same"
    for path in ("testref_path", "draws_path"):
        with np.load(getattr(ad, path)(0)) as a, np.load(getattr(v, path)(0)) as b:
            assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files), path


def test_unlabelled_view_captures_and_scores(tmp_path, monkeypatch, small):  # noqa: F811
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_ood")
    xo = 3 * torch.randn(ad.n, 4, generator=torch.Generator().manual_seed(1))
    v = views.derive(ad, views.View("ood_toy", False, 3, ((), 0)),   # ood.NO_CURVE
        test_images=lambda seed: TensorDataset(xo, torch.full((ad.n,), -1)))
    assert not views.labelled(v) and views.labelled(ad)
    assert views.report_name(v, "rescore") == "rescore_ood_toy" and views.report_name(ad, "rescore") == "rescore"
    methods = M.resolve(METHODS, ad)
    torch.manual_seed(0)
    run.fit(ad, 0, CPU, methods, False)
    capture.test(v, 0, CPU)
    net, post = ad.load(0, CPU)
    sampler = ad.sampler(post, CPU)
    capture.seed_draws(sampler, 3 * 1_000_003)   # batch 0 on the view's stream
    ap = 0.0
    for _ in range(ad.ref_draws):
        with sampler.draw():
            ap = ap + torch.softmax(net(xo[:ad.mc_batch]), -1)
    with np.load(v.draws_path(0)) as z:
        assert int(z["stream"]) == 3 and np.array_equal(z["mean_probs"][:ad.mc_batch], (ap / ad.ref_draws).numpy())
    with np.load(v.testref_path(0)) as z:
        assert not any(k.startswith(("conf_m", "score_m", "loss_m", "brier_m", "kl_m")) for k in z.files)
        assert int(z["curve_draws"]) == 0
    assert json.loads(v.curve_path(0).read_text())["curve"] == {}   # no curve drawn
    assert cli.missing(v, 0, run.SCORE_NEEDS) == []   # preflight: the curve json (the test step's summary) is there
    SC.score(v, 0, CPU, methods, views.report_name(v, "rescore"), False)
    rep = reports.load(ad.model, 0, "rescore_ood_toy")
    assert rep["labelled"] is False and rep["mc_reference"] == {} and set(rep["methods"]) == set(METHODS)
    df = reports.frame([ad.model], [0], "rescore_ood_toy")
    assert rep["mc_curve"] == {} and not df["method"].str.startswith("MC-").any()   # no MC-m rows: no MC equivalent
    for name, row in rep["methods"].items():
        reports.check_row(row, name, reports.required("softmax", labelled=False))
        assert row["nll"] is None and not set(reports.LABEL[2:]) & set(row), name
    assert not set(reports.required("softmax", labelled=False)) & set(reports.LABEL)
    for method in methods:   # the saved ID fits, read from the base dir: a fit step on the view refits nothing
        if method.fitted:
            fit = torch.load(ad.fit_path(0, method.name), weights_only=False)
            assert v.fit_path(0, method.name) == ad.fit_path(0, method.name)
            assert rep["methods"][method.name]["fit_sig"] == method.sig(fit), method.name
    stamp = {f: f.stat().st_mtime_ns for f in (tmp_path / "m").glob("fit_*")}
    run.fit(v, 0, CPU, methods, False)
    assert {f: f.stat().st_mtime_ns for f in (tmp_path / "m").glob("fit_*")} == stamp
    assert not list((tmp_path / "m").rglob("ood_toy/fit_*"))


def test_no_curve_keeps_the_reference(tmp_path, monkeypatch, small):  # noqa: F811
    """A view without a curve (ood.NO_CURVE) draws the reference and its draws bit for bit as with the model's curve:
    only the curve's stream is left out."""
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_nocurve")
    test_images = lambda seed: TensorDataset(ad.x, torch.full((ad.n,), -1))
    full, none = (views.derive(ad, views.View(n, False, 3, c), test_images=test_images)
        for n, c in (("full", None), ("none", ((), 0))))
    for v in (full, none):
        capture.test(v, 0, CPU)
    with np.load(full.draws_path(0)) as a, np.load(none.draws_path(0)) as b:   # provenance: the curve's draws
        assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files if k != "provenance")
    with np.load(full.testref_path(0)) as a, np.load(none.testref_path(0)) as b:
        assert {k for k in a.files if not k.startswith("kl_m")} == set(b.files)
        assert all(np.array_equal(a[k], b[k]) for k in b.files if k not in ("curve_draws", "provenance"))
    assert set(json.loads(full.curve_path(0).read_text())["curve"]) == {"1", "2", "4", "8", "16"}
