"""cvp.pipeline.methods.ledd_points on the fake adapter (CPU): the name resolves and reads back, the cache holds the
fitted L-EDD student's logit moments and its test predictive, the method's predictive is the mean link over its points
mu + sigma * eps_k, its start points (fixed set 0, N(0, 1)) give the student's sampled predictive to sampling noise, and
the score step writes its row with L-EDD's cost."""
import numpy as np
import pytest
import torch
from fake import CPU, FakeAdapter, fake_model

from cvp.evaluation import heads, names, reports
from cvp.pipeline import capture, cli, fitting as FIT, score as SC
from cvp.pipeline.methods import base as B, hybrid as H, ledd_points as LP, resolve

S = 64
NAME = f"h_ledd2mc_at2_S{S}_c0_frozen"


@pytest.fixture(params=[pytest.param(h, marks=pytest.mark.slow) for h in ("softmax", "sigmoid")])
def ad(request, tmp_path, monkeypatch):
    """A fake model with a fitted L-EDD student (3 epochs, one lr) and the learned-point method's fit saved."""
    for k, v in (("LORA_EPOCHS", 3), ("TEMP_EPOCHS", 2), ("LORA_LRS", (1e-3,)), ("MAX_EXTEND", 0)):
        monkeypatch.setattr(FIT, k, v)
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    monkeypatch.setattr(B, "FIT_DIR", None)
    a = fake_model(tmp_path / "m", request.param, monkeypatch, f"fake_ledd_points_{request.param}")
    for m in resolve(["ledd", NAME], a):
        torch.manual_seed(0)
        cli.save_pt(B.fit_path(a, 0, m.name), m.fit(a, 0, CPU))
    return a


def _ctx(ad):
    z = np.load(ad.testref_path(0))
    ctx = B.Context(ad, 0, CPU, torch.as_tensor(z["map_probs"]), z["question_id"], z["labels"])
    ctx.ed_points = SC.Scoring(ad, 0, CPU, z).ed_points
    return ctx


def test_the_name_resolves_and_reads_back():
    assert names.method(NAME) == NAME
    assert type(resolve([NAME], FakeAdapter(None))[0]) is LP.LeddPoints
    for bad in (f"h_ledd2mc_at2_S{S}_c0", f"h_ledd2mc_at2_S{S}_b0"):   # only trained points on the frozen student
        with pytest.raises(ValueError):
            LP.LeddPoints(bad)


def test_predict_is_the_mean_link_over_the_points(ad):
    led, m = resolve(["ledd", NAME], ad)
    student = led.predict(ad, 0, B.load_fit(ad, 0, "ledd"), _ctx(ad))["ledd"]
    z = np.load(LP.cache_path(ad, 0))
    mu, var = torch.as_tensor(z["test_mean"]), torch.as_tensor(z["test_var"])
    assert torch.equal(mu, student.spec["mu"]) and torch.equal(var, student.spec["var"])
    assert torch.equal(torch.as_tensor(z["test_probs"]), student.q)
    fit = B.load_fit(ad, 0, NAME)
    eps = fit["state"]["eps"]
    q = m.predict(ad, 0, fit, _ctx(ad))[NAME].q
    torch.testing.assert_close(q, heads.probs(ad.head, mu + var.sqrt() * eps[:, None]).mean(0), rtol=1e-5, atol=1e-6)
    rec = fit["grid"][fit["lr"]]
    assert np.isfinite(rec["start_holdout"]) and rec["n_trainable"] == S * ad.n_classes


def test_the_start_points_give_the_student_predictive(ad):
    """S = 4000 points of fixed set 0 against the student's 1000 draws per row: the KL of a row (summed over the
    sigmoid head's 40 answers) below 1e-2, its mean below 5e-3 (the noise of 1000 draws: about 4e-3 on the sigmoid
    head, 1e-3 on the softmax head)."""
    big = LP.LeddPoints("h_ledd2mc_at2_S4000_c0_frozen")
    start, _ = H.fixed_set(LP.NoDraws(), 0, 4000, [ad.n_classes], CPU)
    q = big.predict(ad, 0, B.load_fit(ad, 0, NAME) | {"state": {"eps": start}}, _ctx(ad))[big.name].q.double()
    p = torch.as_tensor(np.load(LP.cache_path(ad, 0))["test_probs"]).double()
    if ad.head == "sigmoid":
        kl = (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum(-1)
    else:
        kl = (p * (p / q).log()).sum(-1)
    assert kl.max() < 1e-2 and kl.mean() < 5e-3


def test_the_score_step_writes_its_row(ad):
    SC.score(ad, 0, CPU, resolve(["ledd", NAME], ad), "ledd_lp", False)
    rows = reports.load(ad.model, 0, "ledd_lp")["methods"]
    assert rows[NAME]["ed_draws"] == S and rows[NAME]["flops_rel"] == rows["ledd"]["flops_rel"]
