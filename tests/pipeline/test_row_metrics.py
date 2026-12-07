"""CPU: score.Scoring.metrics, the one function that builds a row's metrics, gives every required key in each of its
forms (None by rule where a form cannot have a metric), and reports.write_run refuses a row without one."""
import numpy as np
import pytest
import torch
from fake import fake_model

from cvp.evaluation import reports
from cvp.pipeline import capture, score as SC


@pytest.fixture
def sc(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "CURVE_DRAWS", 16)
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_rows")
    return SC.Scoring(ad, 0, torch.device("cpu"), np.load(ad.testref_path(0)))


def keys(sc) -> set:
    return set(reports.required(sc.ad.head, True, new=True)) - {"flops_rel"}


def test_every_form_gives_every_metric(sc):
    draws = torch.from_numpy(sc.draws_np[:, :4]).float()
    q = sc.ref["mean"]
    point, _ = sc.metrics(q, None, {"kind": "point", "probs": q})
    assert keys(sc) <= set(point) and point["mi_spearman"] is None and point["mi_absdiff"] is None
    assert point["ed_h"] is not None
    many, rec = sc.metrics(spec={"kind": "draws", "probs": draws})
    assert keys(sc) <= set(many) and None not in (many["mi_spearman"], many["mi_absdiff"], many["ed_e"])
    one, _ = sc.metrics(spec={"kind": "draws", "probs": draws[:, :1]})
    assert one["mi_spearman"] is None and one["ed_h"] is not None   # one draw: a point mass
    kept, _ = sc.metrics(rec=rec)
    assert keys(sc) <= set(kept) and kept["ed_h"] is None and kept["kl_to_mc"] == pytest.approx(many["kl_to_mc"])
    nostore, _ = sc.metrics(q, None, None)
    assert nostore["ed_h"] is None and nostore["ed_e"] is None


def test_write_run_refuses_a_partial_row(sc):
    row = sc.metrics(spec={"kind": "draws", "probs": torch.from_numpy(sc.draws_np[:, :4]).float()})[0]
    row["flops_rel"] = 1.0
    reports.check_row(row, "cvp", reports.required("softmax", new=True))
    with pytest.raises(KeyError, match="ed_h"):
        reports.check_row({k: v for k, v in row.items() if k != "ed_h"}, "cvp", reports.required("softmax", new=True))
    hole = row | {"ed_h": None, "ed_e": None}
    with pytest.raises(KeyError, match="ed_h"):
        reports.check_row(hole, "cvp", reports.required("softmax", new=True))
    reports.check_row(hole | {"holes": {"keys": ["ed_h", "ed_e"], "why": "no stored distribution"}}, "cvp",
        reports.required("softmax", new=True))


def test_fixed_points_are_scored_as_their_discrete_measure():
    """S fixed atoms whose measure equals the reference's distribution: the "points" ED (V-statistic within term) is
    near 0, while scoring the same atoms as random draws (U-statistic) is clearly negative."""
    from cvp.pipeline import energy as ED
    g = torch.Generator().manual_seed(0)
    atoms = torch.softmax(torch.randn(8, 4, 5, generator=g), -1)                       # [N, S = 4, K]
    pick = torch.randint(0, 4, (8, 4096), generator=g)
    t = atoms.gather(1, pick.unsqueeze(-1).expand(-1, -1, 5))                          # reference draws from the atoms
    w = ED.teacher_within(t, torch.device("cpu"))
    pts = ED.method_ed({"kind": "points", "probs": atoms}, t, w, torch.device("cpu"), "counter")
    drw = ED.method_ed({"kind": "draws", "probs": atoms}, t, w, torch.device("cpu"), "counter")
    for geom in ED.GEOMS:
        assert pts[geom].abs().max() < 0.02 and drw[geom].max() < -0.2
