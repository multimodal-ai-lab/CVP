"""CPU: the adapter's fit settings (ModelAdapter fit_batch, accum, check_every, epoch_caps, step_caps, fit_draws,
fit_plateau) reach the twin and student fits (Method.knobs, fitting.cfg_for, calibrate's step cap), their defaults keep
today's fits, and the LLM adapter sets run_cvp's protocol."""
import math
from types import MappingProxyType

import torch
from fake import CPU, FakeAdapter, make_inputs

from cvp.evaluation import reports
from cvp.pipeline import capture, fitting as FIT, methods as M
from cvp.pipeline.adapters.llm import LLMAdapter
from cvp.pipeline.methods import base as B


def test_default_knobs_are_todays():
    ad = FakeAdapter(None)
    twin, student, cached = M.method("cvp"), M.method("bdk"), M.method("streamlining")
    assert twin.knobs(ad) == {"batch": ad.fit_batch, "accum": ad.accum, "check_every_examples": FIT.ES_EVERY,
        "step_cap": None, "plateau": True, "readout_draws": 1000}
    assert student.knobs(ad) == {"batch": ad.fit_batch, "accum": ad.accum, "check_every_examples": FIT.ES_EVERY,
        "step_cap": None, "plateau": False}
    assert cached.knobs(ad)["batch"] == FIT.LOGIT_BATCH and cached.knobs(ad)["accum"] == 1
    assert twin.cfg(ad, 0.01, 50, CPU) == FIT.cfg_for(0.01, 50, CPU, True, ad.accum)
    assert student.cfg(ad, 1e-3, 300, CPU) == FIT.cfg_for(1e-3, 300, CPU, False, ad.accum)


def test_llm_adapter_sets_run_cvps_protocol():
    ad = LLMAdapter("obqa_llama2_lora_ivon")
    k = M.method("cvp_layer").knobs(ad)
    assert k == {"batch": 4, "accum": 1, "check_every_examples": None, "step_cap": 3000, "plateau": False,
        "readout_draws": 256}
    assert M.method("cvp_layer").stage(True).step_cap(ad) == 6000   # the cap rule's refit


def test_calibrate_stops_at_the_step_cap():
    torch.manual_seed(0)
    w = torch.nn.Linear(3, 1)
    w.log_T = torch.nn.Parameter(torch.zeros(1), requires_grad=False)   # calibrate's printout reads it
    x, y = torch.randn(40, 3), torch.randn(40, 1)
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)   # 10 batches
    loss = lambda m, b: ((m(b[0]) - b[1]) ** 2).mean()
    cfg = FIT.cfg_for(0.01, 1000, CPU, False, 2, None, 13)   # 5 steps per epoch: 3 epochs, the last cut at step 13
    rec = FIT.calibrate(w, data, loss, cfg, es_loader=data)
    assert rec["steps"] == rec["max_steps"] == 13 and rec["max_epochs"] == math.ceil(13 / 5) == 3
    assert rec["hit_epoch_cap"] and rec["es_every_examples"] is None and rec["es_checks"] == 3
    assert "steps" not in FIT.calibrate(w, data, loss, FIT.cfg_for(0.01, 2, CPU, False, 2, None), es_loader=data)


def _linear_fit():
    torch.manual_seed(0)
    w = torch.nn.Linear(3, 1)
    w.log_T = torch.nn.Parameter(torch.zeros(1), requires_grad=False)   # calibrate's printout reads it
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(40, 3), torch.randn(40, 1)),
        batch_size=4)
    return w, data, lambda m, b: ((m(b[0]) - b[1]) ** 2).mean()


def test_checkpoints_leave_the_fit_unchanged_and_are_removed_at_its_end(tmp_path):
    w, data, loss = _linear_fit()
    rec = FIT.calibrate(w, data, loss, FIT.cfg_for(0.01, 6, CPU, False, 1, None), es_loader=data)
    w2, data, loss = _linear_fit()
    stem = tmp_path / "fit_x.lr0.01"
    rec2 = FIT.calibrate(w2, data, loss, FIT.cfg_for(0.01, 6, CPU, False, 1, None, checkpoint=stem), es_loader=data)
    assert rec2 == rec and all(torch.equal(a, b) for a, b in zip(w.parameters(), w2.parameters()))
    assert not list(tmp_path.iterdir())


def test_a_killed_fit_resumes_from_its_last_checkpoint(tmp_path, monkeypatch):
    stem, real, calls = tmp_path / "fit_x.lr0.01", FIT._holdout_nll, []

    def dies_at_check_3(*a):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a)
    monkeypatch.setattr(FIT, "_holdout_nll", dies_at_check_3)
    w, data, loss = _linear_fit()
    cfg = FIT.cfg_for(0.01, 6, CPU, False, 1, None, checkpoint=stem)
    try:
        FIT.calibrate(w, data, loss, cfg, es_loader=data)
    except KeyboardInterrupt:
        pass
    last = torch.load(f"{stem}.last.pt", weights_only=False)
    assert last["n_checks"] == 2 and last["at_epoch"] == 2 and (tmp_path / "fit_x.lr0.01.best.pt").exists()
    monkeypatch.setattr(FIT, "_holdout_nll", real)
    w, data, loss = _linear_fit()
    rec = FIT.calibrate(w, data, loss, FIT.cfg_for(0.01, 6, CPU, False, 1, None, checkpoint=stem, resume=True),
        es_loader=data)
    assert rec["es_checks"] == 6 and rec["best_holdout_nll"] <= last["best_nll"] and not list(tmp_path.iterdir())


def test_a_grid_rung_that_cannot_win_stops_early():
    w, data, loss = _linear_fit()
    cfg = FIT.cfg_for(0.01, 30, CPU, False, 1, None)
    cfg.beat = 1e-9   # a grid best this rung never reaches
    rec = FIT.calibrate(w, data, loss, cfg, es_loader=data)
    assert rec["stopped_cannot_win"] and rec["es_checks"] == FIT.CANNOT_WIN_CHECKS
    w, data, loss = _linear_fit()
    assert "stopped_cannot_win" not in FIT.calibrate(w, data, loss, FIT.cfg_for(0.01, 30, CPU, False, 1, None),
        es_loader=data)


class RunCVP(FakeAdapter):
    """The fake adapter under LLM-like fit settings."""
    fit_batch, accum, check_every, fit_draws, fit_plateau = 4, 1, None, 16, False
    step_caps = MappingProxyType({"cvp": 7})
    m_values = (1, 2, 4, 8, 16)   # the MC-m curve within capture.CURVE_DRAWS 16


def test_a_twin_fit_follows_the_adapter(tmp_path, monkeypatch):
    ad = RunCVP(tmp_path)
    ad.model = "fake_knobs"
    monkeypatch.setitem(reports.REPORT_DIRS, ad.model, str(tmp_path))
    monkeypatch.setattr(B, "FIT_DIR", None)
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    make_inputs(ad)
    torch.manual_seed(0)
    rec = M.method("cvp").fit(ad, 0, CPU)
    r = rec["grid"][rec["lr"]]
    assert r["steps"] == 7 and r["es_every_examples"] is None   # 30 rows, 24 fit rows: 6 steps per epoch
    p = rec["provenance"]
    assert (p["protocol.step_cap"], p["protocol.readout_draws"], p["protocol.batch"], p["protocol.plateau"]) == \
        (7, 16, 4, False)
