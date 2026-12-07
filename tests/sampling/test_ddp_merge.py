"""cvp.sampling.ddp — single-process no-ops and the file-based rank merge.

The multi-rank path is exercised without a real process group by monkeypatching
the rank/world accessors: "rank 1" writes its shard file and steps aside, then
"rank 0" writes, merges, and cleans up — the same call order torchrun produces.
"""
import numpy as np

from cvp.sampling import ddp


def test_single_process_noops(tmp_path):
    qids = np.array([3, 1, 2])
    arrays = {"x": np.array([30.0, 10.0, 20.0])}
    q, a = ddp.merge_ranks(tmp_path / "g", qids, arrays)
    assert q is qids and a is arrays
    assert ddp.world_size() == 1 and ddp.rank() == 0 and ddp.is_main()
    assert ddp.rank_seed(7) == 7
    assert ddp.bcast({"k": 1}) == {"k": 1}
    ddp.barrier()
    ddp.shutdown()


def test_merge_ranks_two_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(ddp, "world_size", lambda: 2)
    monkeypatch.setattr(ddp, "barrier", lambda: None)

    monkeypatch.setattr(ddp, "rank", lambda: 1)
    q1 = np.array([1, 3, 5, 1])                      # own tail-pad duplicate
    r = ddp.merge_ranks(tmp_path / "g", q1,
        {"x": np.array([10.0, 30.0, 50.0, 10.0])})
    assert r == (None, None)

    monkeypatch.setattr(ddp, "rank", lambda: 0)
    q0 = np.array([0, 2, 4, 5])                      # cross-rank overlap on qid 5
    q, a = ddp.merge_ranks(tmp_path / "g", q0,
        {"x": np.array([0.0, 20.0, 40.0, 50.0])})
    assert sorted(q.tolist()) == [0, 1, 1, 2, 3, 4, 5, 5]

    # The shared dedup convention (first occurrence per qid, ascending order)
    # must recover exactly the dataset, duplicates and overlap removed.
    _, first = np.unique(q, return_index=True)
    order = first[np.argsort(q[first])]
    assert q[order].tolist() == [0, 1, 2, 3, 4, 5]
    assert a["x"][order].tolist() == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert not list(tmp_path.glob("*.rank*.npz"))    # rank files cleaned up


def test_rank_seed_distinct(monkeypatch):
    monkeypatch.setattr(ddp, "rank", lambda: 3)
    assert ddp.rank_seed(0) == 30_000
    assert ddp.rank_seed(5) != 5
