"""CPU: the default metric set (fidelity.uncertainty, auroc, ood_auroc) on hand-made predictives, its place in the rows
(heads.compare, heads.from_record, SC.fill_default), the report rules for it (reports.required, check_row) and the
post-hoc OOD-detection AUROC from two predictions files (views.ood_detection)."""
import itertools

import numpy as np
import pytest
import torch

from cvp.evaluation import fidelity, heads, reports
from cvp.pipeline import score as SC, views


def brute_auroc(score, pos) -> float:
    """The weighted Mann-Whitney statistic over every pair (ties one half)."""
    num = den = 0.0
    for i, j in itertools.product(range(len(score)), repeat=2):
        w = pos[i] * (1 - pos[j])
        num += w * (1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0)
        den += w
    return num / den


def test_auroc_matches_the_pairwise_count_with_ties():
    g = torch.Generator().manual_seed(0)
    score = torch.randint(0, 4, (40,), generator=g).float()   # many ties
    pos = (torch.rand(40, generator=g) < 0.4).float()
    assert fidelity.auroc(score, pos) == pytest.approx(brute_auroc(score.tolist(), pos.tolist()), abs=1e-12)


def test_auroc_soft_weights_and_edge_cases():
    score = torch.tensor([0.1, 0.4, 0.4, 0.9, 0.2])
    soft = torch.tensor([0.0, 0.3, 1.0, 0.6, 0.9])   # the VQA score's soft correctness as a weight
    assert fidelity.auroc(score, soft) == pytest.approx(brute_auroc(score.tolist(), soft.tolist()), abs=1e-12)
    assert fidelity.auroc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.0, 1.0, 1.0])) == 1.0
    assert fidelity.auroc(torch.tensor([3.0, 2.0, 1.0]), torch.tensor([0.0, 1.0, 1.0])) == 0.0
    assert fidelity.auroc(torch.ones(4), torch.tensor([0.0, 1.0, 0.0, 1.0])) == 0.5   # all tied
    assert fidelity.auroc(torch.rand(5), torch.ones(5)) is None    # no negative
    assert fidelity.auroc(torch.rand(5), torch.zeros(5)) is None   # no positive
    with pytest.raises(ValueError, match="NaN"):
        fidelity.auroc(torch.tensor([0.1, float("nan")]), torch.tensor([0.0, 1.0]))


def test_uncertainty_on_a_hand_made_predictive():
    conf = torch.tensor([0.9, 0.6, 0.5, 0.8])
    h = torch.tensor([0.2, 0.9, 1.1, 0.4])
    mi = torch.tensor([0.05, 0.3, 0.2, 0.1])
    correct = torch.tensor([1.0, 0.0, 0.0, 1.0])
    out = fidelity.uncertainty(conf, h, mi, correct)
    assert out["entropy_mean"] == pytest.approx(0.65)
    assert out["mi_mean"] == pytest.approx(0.1625)
    assert out["aleatoric_mean"] == pytest.approx(0.65 - 0.1625)
    assert out["conf_mean"] == pytest.approx(0.7)
    assert out["entropy_auroc_err"] == 1.0   # both errors have the highest entropy
    assert out["mi_auroc_err"] == 1.0
    assert set(out) == set(reports.UNCERTAINTY + reports.DETECTION)


@pytest.mark.parametrize("correct", [torch.ones(4), torch.zeros(4)], ids=["all-correct", "all-wrong"])
def test_uncertainty_one_class_and_point_mass(correct):
    nan = torch.full((4,), float("nan"))
    out = fidelity.uncertainty(torch.rand(4), torch.rand(4), nan, correct)
    assert out["entropy_auroc_err"] is None and out["mi_auroc_err"] is None
    assert out["mi_mean"] is None and out["aleatoric_mean"] is None
    assert set(fidelity.uncertainty(torch.rand(4), torch.rand(4), nan)) == set(reports.UNCERTAINTY)   # no labels


def test_ood_auroc():
    rec = lambda h, mi: {"entropy": np.array(h, np.float32), "mi": np.array(mi, np.float32)}
    out = fidelity.ood_auroc(rec([0.1, 0.2], [0.0, 0.1]), rec([0.5, 0.6, 0.3], [0.2, 0.3, 0.4]))
    assert out == {"ood_auroc_entropy": 1.0, "ood_auroc_mi": 1.0}
    nan = [float("nan")] * 2
    assert fidelity.ood_auroc(rec([0.1, 0.5], nan), rec([0.1, 0.5], nan)) == {"ood_auroc_entropy": 0.5,
        "ood_auroc_mi": None}


def softmax_case(n: int = 50, k: int = 4):
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(2 * torch.randn(n, k, generator=g), -1)
    y = torch.randint(0, k, (n,), generator=g)
    ref = heads.reference("softmax", p, fidelity.entropy(p) - 0.05, y)
    q = torch.softmax(torch.randn(n, k, generator=g), -1)
    return q, 0.1 * torch.rand(n, generator=g), ref


def test_rows_carry_the_default_set():
    q, mi, ref = softmax_case()
    rec = heads.per_example("softmax", q, mi, ref)
    want = fidelity.uncertainty(rec["conf"], rec["entropy"], rec["mi"], rec["correct"])
    row = heads.compare("softmax", q, mi, ref)
    assert {k: row[k] for k in want} == want
    ref_rec = heads.per_example("softmax", ref["mean"], ref["MI"], ref)
    assert {k: heads.from_record("softmax", rec, ref_rec)[k] for k in want} == want
    point = heads.compare("softmax", q, None, ref)
    assert point["mi_mean"] is None and point["aleatoric_mean"] is None and point["entropy_auroc_err"] is not None


def test_sigmoid_row_weighs_the_soft_score():
    g = torch.Generator().manual_seed(2)
    p, q = torch.rand(30, 6, generator=g), torch.rand(30, 6, generator=g)
    y = (torch.rand(30, 6, generator=g) < 0.3).float() * 0.6
    ref = heads.reference("sigmoid", p, fidelity.bern_entropy(p) - 0.1, y)
    rec = heads.per_example("sigmoid", q, None, ref)
    row = heads.compare("sigmoid", q, None, ref)
    assert row["entropy_auroc_err"] == pytest.approx(brute_auroc(rec["entropy"].tolist(),
        (1 - rec["correct"]).tolist()), abs=1e-9)


def test_fill_default_on_kept_rows():
    q, mi, ref = softmax_case()
    rec = heads.per_example("softmax", q, mi, ref)
    row = {"kl_to_mc": 0.1}
    SC.fill_default("cvp", row, {"cvp": rec})
    assert row["entropy_mean"] == pytest.approx(float(rec["entropy"].astype(np.float64).mean()))
    half = {f: v[:25] for f, v in rec.items()}, {f: v[25:] for f, v in rec.items()}
    blocked = {"blocks": [{"kl_to_mc": 0.1}, {"kl_to_mc": 0.2}], "blocks_m": 2}
    SC.fill_default("mc2", blocked, {"mc2_b0": half[0], "mc2_b1": half[1]})
    assert blocked["mi_mean"] == pytest.approx(np.mean([heads.default_set(h)["mi_mean"] for h in half]))
    assert "entropy_mean" in blocked["blocks"][1]
    kept = {"entropy_mean": 7.0}
    SC.fill_default("cvp", kept, {})   # a row that has the set is not touched
    assert kept == {"entropy_mean": 7.0}


def test_required_and_check_row():
    old = reports.required("softmax")
    assert not set(old) & set(reports.UNCERTAINTY + reports.DETECTION)   # stored rows stay complete
    assert set(reports.required("softmax", new=True)) - set(old) == set(reports.UNCERTAINTY + reports.DETECTION)
    assert set(reports.required("softmax", False, new=True)) - set(reports.required("softmax", False)) == \
        set(reports.UNCERTAINTY)
    keys = reports.UNCERTAINTY + reports.DETECTION
    point = dict.fromkeys(keys, None) | {"entropy_mean": 1.0, "conf_mean": 0.5}
    reports.check_row(point, "map", keys)   # MI keys None on a point method, an AUROC None when undefined
    with pytest.raises(KeyError, match="mi_mean"):
        reports.check_row(point, "cvp", keys)
    with pytest.raises(KeyError, match="conf_mean"):
        reports.check_row({k: v for k, v in point.items() if k != "conf_mean"}, "map", keys)


def test_ood_detection_from_two_predictions_files(tmp_path, monkeypatch):
    monkeypatch.setitem(reports.REPORT_DIRS, "cifar10_resnet20_ivon", str(tmp_path))
    g = np.random.default_rng(0)
    for name, shift, n in (("report", 0.0, 20), ("ood_svhn", 1.0, 15)):
        recs = {a: {"entropy": (g.random(n) + shift).astype(np.float32), "mi": (g.random(n) * 0.1 + shift / 10)
            .astype(np.float32)} for a in ("cvp", "reference")}
        recs["lora"] = {"entropy": g.random(n).astype(np.float32), "mi": np.full(n, np.nan, np.float32)}   # old name
        reports.write_predictions("cifar10_resnet20_ivon", 0, np.arange(n), np.zeros(n, int), recs, name)
    out = views.ood_detection("cifar10_resnet20_ivon", 0, "ood_svhn")
    assert set(out) == {"cvp", "reference", "bdk"}
    assert out["cvp"]["ood_auroc_entropy"] > 0.9 and out["bdk"]["ood_auroc_mi"] is None
    with pytest.raises(KeyError, match="ledd"):
        views.ood_detection("cifar10_resnet20_ivon", 0, "ood_svhn", methods=["ledd"])
