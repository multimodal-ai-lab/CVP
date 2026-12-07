"""reports.frame / seed_stats / examples: a temporary report tree of two models, the variant switch, the paper
names, the budget rows, the seed statistics, the predictions table, and one smoke on the real tree. CPU, seconds."""
import json
import math

import numpy as np
import pytest

from cvp.evaluation import reports


def _report(seed: int, kl: float, head: str = "softmax") -> dict:
    """A tiny report: methods map / cvp_layer (paper cvp) / cvp_n100 (budget 100), the MC reference, curve and ED
    floor."""
    return {"head": head,
        "methods": {"map": {"kl_to_mc": 2 * kl, "nll": 0.5, "mi_absdiff": None, "point": True, "fit_file": "x.pt"},
            "cvp_layer": {"kl_to_mc": kl, "nll": 0.4, "mi_absdiff": 0.01, "fit_lr": 0.01, "grid": [1, 2]},
            "cvp_n100": {"kl_to_mc": 3 * kl, "nll": 0.45}},
        "paper_methods": {"map": "map", "cvp": "cvp_layer"},
        "paper_budget": {"cvp": {"100": "cvp_n100", "10000": "cvp_layer"}},
        "mc_reference": {"nll": 0.3},
        "mc_curve": {"1": {"kl_to_mc": 0.1}, "16": {"kl_to_mc": 0.01}},
        "ed_floor": {"curve": {"16": {"ed_h_v": 0.002}}}}


@pytest.fixture
def tree(monkeypatch, tmp_path):
    """Models a (seeds 0-2 in "report", seed 0 also in "report_frozen") and b (seed 0, sigmoid head)."""
    monkeypatch.setattr(reports, "REPORT_DIRS", {m: str(tmp_path / m) for m in ("a", "b")})
    for m in ("a", "b"):
        (tmp_path / m).mkdir()
    for s, kl in enumerate((1.0, 2.0, 6.0)):
        reports.write("a", s, _report(s, kl))
    reports.write("a", 0, _report(0, 100.0), name="report_frozen")
    reports.write("b", 0, _report(0, 5.0, head="sigmoid"))
    return tmp_path


def test_frame_long(tree):
    df = reports.frame()
    assert list(df.columns) == ["model", "seed", "method", "metric", "value", "head"]
    assert sorted(df.loc[df.model == "a", "seed"].unique()) == [0, 1, 2]
    a1 = df[(df.model == "a") & (df.seed == 1)].set_index(["method", "metric"])["value"]
    assert a1["cvp_layer", "kl_to_mc"] == 2.0 and a1["map", "kl_to_mc"] == 4.0 and a1["mc_reference", "nll"] == 0.3
    assert a1["MC-16", "ed_h"] == 0.002 and ("MC-1", "ed_h") not in a1.index
    # strings, bools, lists and None are left out
    assert not {"fit_file", "point", "grid"} & set(df.metric) and ("map", "mi_absdiff") not in a1.index
    assert set(df.loc[df.model == "b", "head"]) == {"sigmoid"}


def test_frame_filters_and_variant(tree, monkeypatch):
    df = reports.frame(models=["a"], seeds=[0], methods=["cvp_layer"], metrics=["kl_to_mc"])
    assert df["value"].tolist() == [1.0]
    assert reports.frame(models=["a"], methods=["cvp_layer"], metrics=["kl_to_mc"],
        name="report_frozen")["value"].tolist() == [100.0]
    monkeypatch.setattr(reports, "VARIANT", "report_frozen")   # name=None follows CVP_REPORT
    df = reports.frame(models=["a"], methods=["cvp_layer"], metrics=["kl_to_mc"])
    assert df["seed"].tolist() == [0] and df["value"].tolist() == [100.0]
    with pytest.raises(KeyError, match="kl_to_mx"):
        reports.frame(models=["a"], metrics=["kl_to_mx"])
    with pytest.raises(FileNotFoundError):
        reports.frame(models=["a"], seeds=[7])


def test_frame_paper_and_budget(tree):
    df = reports.frame(models=["a"], paper=True, metrics=["kl_to_mc"])
    assert list(df.columns) == ["model", "seed", "method", "metric", "value", "head", "key"]
    cvp = df[df.method == "cvp"]
    assert cvp["key"].unique().tolist() == ["cvp_layer"] and cvp["value"].tolist() == [1.0, 2.0, 6.0]
    assert "cvp_n100" not in set(df.method) and {"MC-1", "MC-16"} <= set(df.method)
    sz = reports.frame(models=["a"], seeds=[0], paper="budget", methods=["cvp"], metrics=["kl_to_mc"])
    assert sz.set_index("budget")["value"].to_dict() == {100: 3.0, 10000: 1.0}
    assert sz.set_index("budget")["key"].to_dict() == {100: "cvp_n100", 10000: "cvp_layer"}


def test_seed_stats(tree):
    st = reports.seed_stats(reports.frame(paper=True, methods=["cvp"], metrics=["kl_to_mc"]))
    a = st[st.model == "a"].iloc[0]
    v = np.array([1.0, 2.0, 6.0])
    assert a["n"] == 3 and a["mean"] == pytest.approx(3.0)
    assert a["sem"] == pytest.approx(v.std(ddof=1) / math.sqrt(3))
    b = st[st.model == "b"].iloc[0]
    assert b["n"] == 1 and b["mean"] == 5.0 and math.isnan(b["sem"])
    sz = reports.seed_stats(reports.frame(models=["a"], paper="budget", metrics=["kl_to_mc"]))
    assert sz.set_index(["method", "budget"])["mean"].to_dict() == {("cvp", 100): 9.0, ("cvp", 10000): 3.0}


def test_per_seed(tree):
    df = reports.frame(models=["a"], paper=True, methods=["cvp", "mc_reference"], metrics=["kl_to_mc", "nll"])
    v = reports.per_seed(df, [2, 0])
    assert v["cvp", "kl_to_mc"].tolist() == [6.0, 1.0] and v["mc_reference", "nll"].tolist() == [0.3, 0.3]
    assert ("mc_reference", "kl_to_mc") not in v.columns
    reports.write("a", 3, {**_report(3, 1.0), "methods": {"map": {"kl_to_mc": 1.0}}, "paper_methods": {"map": "map"}})
    with pytest.raises(KeyError, match="not on every seed"):   # cvp missing on seed 3
        reports.per_seed(reports.frame(models=["a"], paper=True, methods=["cvp"]), [0, 1, 2, 3])
    with pytest.raises(ValueError, match="duplicate"):
        reports.per_seed(reports.frame(paper=True, methods=["cvp"]), [0])


def _records(seed: int) -> dict:
    """Per-example records of three inputs: map, lora (the old name of bdk) and the reference."""
    return {"map": {"kl": [0.5, 1.0, 1.5], "conf": np.array([0.9, 0.8, 0.7], np.float32)},
        "lora": {"kl": [seed, 2.0, 3.0]}, "reference": {"conf": [0.95, 0.85, 0.75]}}


def test_examples(tree):
    for s in (0, 1):
        reports.write_predictions("a", s, [10, 11, 12], [0, 1, 2], _records(s))
    reports.write_predictions("b", 0, [10, 11, 12], [0, 1, 2], _records(5), name="pipeline")   # an old report name
    df = reports.examples(models=["a"])
    assert list(df.columns) == ["model", "seed", "method", "id", "field", "value"]
    assert len(df) == 2 * 4 * 3 and set(df.method) == {"map", "bdk", "reference"}
    conf = df[(df.seed == 1) & (df.method == "map") & (df.field == "conf")]
    assert conf["id"].tolist() == [10, 11, 12] and conf["value"].tolist() == np.float32([0.9, 0.8, 0.7]).tolist()
    kl = reports.examples(models=["a"], methods=["bdk"], fields=["kl"])
    assert kl.set_index(["seed", "id"])["value"].to_dict() == {(0, 10): 0.0, (0, 11): 2.0, (0, 12): 3.0,
        (1, 10): 1.0, (1, 11): 2.0, (1, 12): 3.0}
    assert reports.examples(models=["b"], methods=["bdk"], fields=["kl"], name="rescore")["value"].tolist() == [5, 2, 3]
    assert reports.examples(models=["b"]).empty   # b has no predictions file of "report"
    with pytest.raises(KeyError, match="lora"):
        reports.examples(models=["a"], methods=["lora"])
    with pytest.raises(FileNotFoundError):
        reports.examples(models=["a"], seeds=[7])


def test_predictions_provenance(tree):
    prov = {"writer": "w", "input.map/kl.path": "x.npz", "input.map/kl.key": "kl_map"}
    path = reports.write_predictions("a", 0, [10, 11, 12], [0, 1, 2], _records(0), name="legacy", provenance=prov)
    with np.load(path) as z:
        assert json.loads(str(z["provenance"])) == prov
    assert set(reports.examples(models=["a"], name="legacy").field) == {"kl", "conf"}   # provenance is no record
