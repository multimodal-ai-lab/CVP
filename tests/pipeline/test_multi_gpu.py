"""CPU: --gpus N on the fake adapter. Two gloo processes write exactly the files of one process: the capture step
(teacher, test, draws: each process captures its shard, rank 0 merges) and the score step of the paper and MC methods
(each process predicts its batches and ED chunks, rank 0 writes). The test shrinks score_batch and the ED chunk, so
each of the two processes gets a share of every loop."""
import json

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from fake import CPU, FakeAdapter
from test_method_conformance import fake_model, small  # noqa: F401  (small: the shrunk fit budgets, a fixture)

from cvp.evaluation import reports
from cvp.pipeline import capture, energy as ED, fitting as FIT, methods as M, provenance as PV, run, score as SC

MODEL = "fake_mgpu"
METHODS = ("paper", "mc2_T", "mc2_alpha")
SMALL = {"TEMP_EPOCHS": 3, "LORA_EPOCHS": 3, "ES_EVERY": 24, "LORA_LRS": (1e-3, 3e-3), "MAX_EXTEND": 1}   # = small


def adapter(root) -> FakeAdapter:
    ad = FakeAdapter(root)
    ad.model, ad.m_values, ad.score_batch = MODEL, (1, 2, 4, 8, 16), 8
    reports.REPORT_DIRS[MODEL] = str(root / "score")
    return ad


def worker(rank: int, world: int, root) -> None:
    """One process of a `world`-process run: the capture into root/capture<world>, the score into report w<world>."""
    if world > 1:
        dist.init_process_group("gloo", init_method=f"file://{root}/pg", rank=rank, world_size=world)
    for k, v in SMALL.items():
        setattr(FIT, k, v)
    capture.CURVE_DRAWS, ED.CHUNK = 16, 8
    PV.REPO = root   # a spawned process: the conftest's provenance root does not reach it
    ad = adapter(root)
    ad.root = root / f"capture{world}"
    capture.run_steps(ad, 0, ("teacher", "test", "draws"), CPU)
    ad.root = root / "score"
    SC.score(ad, 0, CPU, M.resolve(METHODS, ad), f"w{world}", False)
    if world > 1:
        dist.destroy_process_group()


def strip(d):
    """d without its provenance records (they name the process count)."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k != "provenance"}
    return [strip(v) for v in d] if isinstance(d, list) else d


def same_npz(a, b) -> list:
    """The keys where two npz files differ, provenance left out."""
    with np.load(a) as za, np.load(b) as zb:
        keys = sorted(set(za.files) | set(zb.files))
        return [k for k in keys if k != "provenance" and (k not in za.files or k not in zb.files
            or not np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f"))]


@pytest.mark.slow
def test_two_processes_write_the_files_of_one(tmp_path, monkeypatch, small):  # noqa: F811
    ad = fake_model(tmp_path / "score", "softmax", monkeypatch, MODEL)
    run.fit(ad, 0, CPU, M.resolve(METHODS, ad), False)
    the = reports.report_path(MODEL, 0)
    the.write_text(json.dumps({k: v for k, v in json.loads(the.read_text()).items() if k != "ed_floor"}))
    for world in (1, 2):
        (tmp_path / f"capture{world}").mkdir()
        mp.spawn(worker, (world, tmp_path), nprocs=world)
    one, two = (tmp_path / f"capture{w}" for w in (1, 2))
    for f in ("teacher_path", "testref_path", "draws_path"):
        assert not same_npz(getattr(FakeAdapter(one), f)(0), getattr(FakeAdapter(two), f)(0)), f
    assert strip(json.loads(FakeAdapter(one).curve_path(0).read_text())) == \
        strip(json.loads(FakeAdapter(two).curve_path(0).read_text()))
    assert sorted(p.name for p in one.iterdir()) == sorted(p.name for p in two.iterdir())
    r1, r2 = (json.loads(reports.report_path(MODEL, 0, f"w{w}").read_text()) for w in (1, 2))
    assert list(r1["methods"]) == [o for a in M.resolve(METHODS, ad) for o in a.outputs] and r1["ed_floor"]["curve"]
    assert strip(r1) == strip(r2)
    assert r2["methods"]["cvp"]["provenance"]["protocol.processes"] == 2
    assert not same_npz(reports.predictions_path(MODEL, 0, "w1"), reports.predictions_path(MODEL, 0, "w2"))


def test_gpus_runs_capture_and_score_only(monkeypatch):
    for extra in (["--steps", "fit"], ["--adopt"], ["--dry_run"]):
        monkeypatch.setattr("sys.argv", ["run", "--models", "cifar10_resnet20_ivon", "--gpus", "2", *extra])
        with pytest.raises(SystemExit):
            run.main()
