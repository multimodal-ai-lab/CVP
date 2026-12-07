"""cvp.pipeline.provenance: record() with a fake writer, the relative input paths, the git-less code record, diff()
(an older record against a new one), and one writer path end to end on the fake adapter (capture, a MAP + T fit, its
report row and the report: no absolute path, no user name), with the diff CLI's file loader. CPU. The pipeline
conftest makes each test's tmp_path the repo root PV.REPO."""
import getpass
import json
import subprocess

import numpy as np
import pytest
import torch
from fake import CPU
from test_method_conformance import fake_model, small  # noqa: F401  (small: the shrunk fit budgets, a fixture)

from cvp.evaluation import reports
from cvp.pipeline import methods as M, provenance as PV, run, score as SC
from cvp.pipeline.config import NOISE
from cvp.pipeline.methods import base as B

FIELDS = {"writer", "commit", "dirty", "torch", "cuda", "gpu", "NVIDIA_TF32_OVERRIDE", "noise"}


def test_record_holds_the_environment_and_what_the_writer_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    teacher = tmp_path / "results" / "teacher.npz"
    teacher.parent.mkdir()
    teacher.write_bytes(b"12345")
    sibling = tmp_path.parent / "ivon-experiments" / "net.pt"
    sibling.parent.mkdir(exist_ok=True)
    sibling.write_bytes(b"123")
    rec = PV.record("test.writer", {"seed": 3}, {"fit": 6}, {"teacher": teacher, "network": sibling},
        {"teacher": 256}, {"lr": 0.01, "lrs": (1e-4, 3e-4), "lbfgs": {"max_iter": np.int64(200)}})
    assert rec["writer"] == "test.writer" and rec["noise"] == NOISE and rec["NVIDIA_TF32_OVERRIDE"] == "0"
    assert rec["torch"] == torch.__version__ and set(PV.CODE) == {"commit", "dirty"}
    assert {k for k in rec if "." not in k} == FIELDS
    assert rec["seed.seed"] == 3 and rec["stream.fit"] == 6 and rec["draws.teacher"] == 256
    assert rec["protocol.lr"] == 0.01 and rec["protocol.lrs"] == [1e-4, 3e-4]
    assert rec["protocol.lbfgs.max_iter"] == 200 and type(rec["protocol.lbfgs.max_iter"]) is int
    assert {k: v for k, v in rec.items() if k.startswith("input.")} == {"input.teacher": "results/teacher.npz",
        "input.teacher.size": 5, "input.network": "../ivon-experiments/net.pt", "input.network.size": 3}
    assert json.loads(json.dumps(rec)) == rec   # JSON-safe: npz strings and report rows hold it
    with pytest.raises(FileNotFoundError):
        PV.record("test.writer", inputs={"teacher": tmp_path / "missing.npz"})
    with pytest.raises(ValueError, match="outside the workspace"):
        PV.rel("/elsewhere/x.npz")


def test_code_without_git_is_none(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", no_git)
    assert PV.code() == {"commit": None, "dirty": None}


def test_code_inside_another_repo_is_none(tmp_path, monkeypatch):
    """A copy of the code in a folder of another git repo records no commit (the enclosing repo's is not its own)."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "copy").mkdir()
    monkeypatch.setattr(PV, "REPO", tmp_path / "copy")
    assert PV.code() == {"commit": None, "dirty": None}


def test_diff_prints_the_differing_fields(capsys):
    a = {"commit": "abc", "protocol": {"lr": 0.01, "cap": 50}, "gpu": "A100"}
    b = {"commit": "abc", "protocol": {"lr": 0.03, "cap": 50}, "seed": 1}
    assert PV.diff(a, b) == ["gpu", "protocol.lr", "seed"]
    out = capsys.readouterr().out
    assert "protocol.lr: 0.01  |  0.03" in out and "gpu: 'A100'  |  '<missing>'" in out and "commit" not in out
    assert PV.diff(a, a) == [] and "no differences" in capsys.readouterr().out


def test_an_older_record_compares_with_a_new_one(tmp_path, monkeypatch):
    """An older record's absolute input paths (this workspace, another machine's checkout, a sibling repo) map to
    the new relative fields; its host, cudnn, dirty_diff and mtime_ns fields are left out; stored dicts stay as they
    are."""
    monkeypatch.setattr(PV, "REPO", tmp_path / "CVP")
    new = {"writer": "run.score", "commit": "abc", "gpu": "A100", "input.fit": "results/m/fit.pt",
        "input.fit.size": 7, "input.network": "../ivon-experiments/n.pt", "input.network.size": 3,
        "input.draws": "results/m/draws.npz", "input.draws.size": 5}
    old = {"writer": "run.score", "commit": "abc", "gpu": "A100", "host": "node1", "cudnn": 91000, "dirty_diff": None,
        "input.fit.path": str(tmp_path / "CVP" / "results/m/fit.pt"), "input.fit.size": 7, "input.fit.mtime_ns": 1,
        "input.network.path": "/data/x/cvp_bench/ivon-experiments/n.pt", "input.network.size": 3,
        "input.draws.path": "/data/x/cvp_bench/CVP/results/m/draws.npz", "input.draws.size": 5}
    kept = dict(old)
    assert PV.diff({"provenance": old, "lr": 0.01}, {"provenance": new, "lr": 0.01}) == [] and old == kept
    assert PV.current({"writer": "run.adopt", "source": old}) == {"writer": "run.adopt", "source": new}
    assert PV.diff(old, new | {"input.fit": "results/other/fit.pt"}) == ["input.fit"]


def test_capture_fit_and_score_write_their_provenance(tmp_path, monkeypatch, small):  # noqa: F811
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_prov")
    with np.load(ad.teacher_path(0)) as z:
        teacher = json.loads(str(z["provenance"]))
    assert teacher["writer"] == "capture.teacher" and teacher["stream.teacher"] == 0 and teacher["draws.teacher"] == 32
    assert teacher["protocol.batch"] == ad.mc_batch and "input.network" not in teacher   # no checkpoint file
    curve = json.loads(ad.curve_path(0).read_text())["provenance"]
    with np.load(ad.testref_path(0)) as z:
        assert json.loads(str(z["provenance"])) == curve and curve["stream.reference"] == 1

    methods = M.resolve(["map", "map_T"], ad)
    run.fit(ad, 0, CPU, methods, False)
    path = B.fit_path(ad, 0, "map_T")
    fit = torch.load(path, weights_only=False)
    assert fit["provenance"]["input.teacher"] == str(ad.teacher_path(0).relative_to(tmp_path))
    assert fit["provenance"]["protocol.n_fit"] == fit["n_fit"]

    SC.score(ad, 0, CPU, methods, "prov", False)
    rep = reports.load(ad.model, 0, "prov")
    row = rep["methods"]["map_T"]["provenance"]
    assert row["writer"] == "run.score" and row["input.fit"] == str(path.relative_to(tmp_path))
    assert "input.fit" not in rep["methods"]["map"]["provenance"]   # no fit
    assert rep["provenance"]["scorer"] == SC.SCORER and rep["provenance"]["commit"] == PV.CODE["commit"]
    target, preds, port = SC.target_state(ad, 0, "prov")   # provenance stays out of the fit signature
    assert {p for p, *_ in SC.plan(ad, 0, methods, target, preds, port).values()} == {"complete"}

    assert PV.diff(PV.load(path), PV.load(path)) == []
    report = reports.report_path(ad.model, 0, "prov")
    assert PV.load(report, "map_T") == rep["methods"]["map_T"]
    assert PV.load(ad.teacher_path(0))["provenance"] == teacher
    other = tmp_path / "other.pt"
    torch.save(fit | {"provenance": fit["provenance"] | {"gpu": "H100"}}, other)
    assert PV.diff(PV.load(path), PV.load(other)) == ["provenance.gpu"]

    texts = [json.dumps(r) for r in (teacher, curve, fit["provenance"], rep["provenance"])]
    texts += [json.dumps(r["provenance"]) for r in rep["methods"].values()]
    for bad in ("shared storage", "/mnt", "/home", "/tmp", getpass.getuser(), str(tmp_path)):
        assert not any(bad in t for t in texts), bad
