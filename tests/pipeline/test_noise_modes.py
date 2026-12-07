"""CPU checks of the two noise modes (config.NOISE). Under "counter" a readout draw depends only on its row index,
never on the batch or the draw chunk. A stored row stays complete in either mode, and a rescore compares it with a row
of the other mode under new_draws."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cvp.pipeline import config, score as SC, tolerance as TOL
from cvp.pipeline.methods import student_models as ST, twin, twin as TW
from cvp.pipeline.methods.twin import TwinMethod
from cvp.sampling import counter_rng as CR

CPU = torch.device("cpu")
A100, L40S = "NVIDIA A100-SXM4-80GB", "NVIDIA L40S"


def test_noise_of_reads_rows_and_files(tmp_path):
    assert config.noise_of({}) == "cuda" and config.noise_of({"noise": "counter"}) == "counter"
    np.savez(tmp_path / "a.npz", x=1)
    np.savez(tmp_path / "b.npz", x=1, noise="counter")
    with np.load(tmp_path / "a.npz") as a, np.load(tmp_path / "b.npz") as b:
        assert config.noise_of(a) == "cuda" and config.noise_of(b) == "counter"


def test_predictive_counter_draws_follow_the_row(monkeypatch):
    """Any batch and chunk give the same predictive, and row r's draws are normal() at (r * N_DRAWS + j) * K + c."""
    monkeypatch.setattr(config, "NOISE", "counter")
    g = torch.Generator().manual_seed(6)
    mu, var = torch.randn(11, 7, generator=g), torch.rand(11, 7, generator=g)
    q0, mi0 = twin.predictive(mu, var, "sampled", 11, CPU, "softmax", 100)
    for batch, chunk in ((1, 100), (4, 100), (5, 125), (11, 1000)):
        q, mi = twin.predictive(mu, var, "sampled", batch, CPU, "softmax", chunk)
        torch.testing.assert_close(q, q0, rtol=0, atol=1e-6)
        torch.testing.assert_close(mi, mi0, rtol=0, atol=1e-6)
    n, k, r = TW.READOUT_DRAWS, mu.shape[1], 7
    eps = CR.normal((n, k), TW.READOUT_SEED, r * n * k, stream=CR.STREAMS["predictive"])
    torch.testing.assert_close(q0[r], torch.softmax(mu[r] + var[r].sqrt() * eps, -1).mean(0), rtol=0, atol=1e-6)


@pytest.mark.parametrize("head", ["softmax", "sigmoid"])
def test_student_counter_draws_follow_the_row(head):
    """A student's evaluation draws under "counter" do not depend on how the rows are batched."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(5, 4))
    student = ST.Student("gauss_ledd_norm", net, net, "0", 4, None, None, "probs", CPU) if head == "softmax" else \
        ST.SigmoidLEDD(net, net, "0", 4, None, None, "probs", CPU)
    student.noise = "counter"
    x = torch.randn(9, 5)
    with torch.no_grad():
        student.reset()
        whole = student.outputs(x)
        student.reset()
        parts = [student.outputs(x[:4]), student.outputs(x[4:])]
    for key in ("probs", "mi"):
        torch.testing.assert_close(torch.cat([p[key] for p in parts]), whole[key], rtol=0, atol=1e-6)


def plan_one(row: dict | None, record: bool) -> tuple:
    """score.plan of one unfitted twin method (cvp_k1) against a target holding `row`; (path, the row kept to
    compare)."""
    ad = SimpleNamespace(head="softmax", view=None, bench_flops=False, stored_methods=())
    method = TwinMethod("cvp_k1", "cvp", None)
    target = {} if row is None else {"methods": {"cvp_k1": row}}
    path, outs, _ = SC.plan(ad, 0, [method], target, {"cvp_k1": {}} if record else {}, {})["cvp_k1"]
    return path, outs["cvp_k1"][1]


@pytest.mark.parametrize("mode", ["cuda", "counter"])
@pytest.mark.parametrize("stored", ["cuda", "counter"])
def test_a_stored_row_stays_complete_in_either_mode(mode, stored, monkeypatch):
    """A complete row is kept whatever its noise mode; without its record it is rescored and compared with."""
    monkeypatch.setattr(config, "NOISE", mode)
    need = SC.required(SimpleNamespace(head="softmax", view=None, bench_flops=False), None)
    row = {k: 0.1 for k in need} | ({} if stored == "cuda" else {"noise": "counter"})
    assert plan_one(row, True) == ("complete", row)
    assert plan_one(row, False) == ("gpu", row)


def test_row_regime_follows_the_noise_modes(monkeypatch):
    monkeypatch.setattr(config, "NOISE", "counter")
    assert TOL.row_regime(A100, A100, "counter") == "same_gpu"
    assert TOL.row_regime(A100, L40S, "counter") == "cross_gpu"
    assert TOL.row_regime(A100, A100, "cuda") == "new_draws"
    monkeypatch.setattr(config, "NOISE", "cuda")
    assert TOL.row_regime(A100, A100, "cuda") == "same_gpu"
    assert TOL.row_regime(A100, L40S, "cuda") == "new_draws"
    assert TOL.row_regime(A100, A100, "counter") == "new_draws"


def test_rescore_of_a_cuda_row_compares_under_new_draws(monkeypatch):
    """A counter rescore of a stored cuda row passes within new_draws' tolerance, where the same draws would fail;
    a point method draws nothing, so its mode is the current one."""
    monkeypatch.setattr(config, "NOISE", "counter")
    old = {"kl_to_mc": 0.0200, "nll": 0.5000, "aurc": 3.0, "gpu": A100}
    new = {"kl_to_mc": 0.0205, "nll": 0.5004, "aurc": 3.1}
    reg = TOL.row_regime(old["gpu"], A100, SC.row_noise("cvp", old))
    assert reg == "new_draws" and SC.repro("cvp", new, old, reg, 10000) == pytest.approx(0.1 / 3.0)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        SC.repro("cvp", new, old, TOL.row_regime(old["gpu"], A100, "counter"), 10000)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        SC.repro("cvp", new | {"nll": 0.502}, old, reg, 10000)
    assert SC.row_noise("map", {}) == "counter" and SC.row_noise("cvp", {}) == "cuda"
