"""Selective-prediction metrics must not depend on the order of tied examples.

A selective classifier accepts everything with confidence >= tau, so tied examples are
admitted as a group and the coverages between them are unreachable. Integrating over those
interior points makes AURC a function of the row order in the predictions file — stably, since
the sort is stable, but arbitrarily.
"""
import torch

from cvp.evaluation.label_metrics import (
    AURC,
    CoverageAtRisk,
    compute_risk_coverage,
    group_boundaries,
)


def test_group_boundaries_marks_last_of_each_run():
    conf = torch.tensor([0.9, 0.5, 0.5, 0.5, 0.2])          # descending, one run of 3
    keep = group_boundaries(conf)
    assert keep.tolist() == [True, False, False, True, True]


def test_group_boundaries_all_distinct_keeps_everything():
    conf = torch.tensor([0.9, 0.8, 0.7])
    assert group_boundaries(conf).all()


def test_aurc_is_invariant_to_permutation_with_ties():
    """The whole point: same data, shuffled rows, same number."""
    torch.manual_seed(0)
    n = 500
    conf = torch.rand(n).round(decimals=2)                   # forces many ties
    acc = (torch.rand(n) < conf).double()
    metric = AURC()

    base = float(metric.compute(acc, conf))
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        p = torch.randperm(n, generator=g)
        assert float(metric.compute(acc[p], conf[p])) == base


def test_coverage_at_risk_is_invariant_to_permutation_with_ties():
    torch.manual_seed(1)
    n = 500
    conf = torch.rand(n).round(decimals=2)
    acc = (torch.rand(n) < conf).double()
    metric = CoverageAtRisk(risk_levels=[0.05, 0.1, 0.2])

    base = {k: float(v) for k, v in metric.compute(acc, conf).items()}
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        p = torch.randperm(n, generator=g)
        got = {k: float(v) for k, v in metric.compute(acc[p], conf[p]).items()}
        assert got == base


def test_tied_pair_area_does_not_depend_on_which_is_first():
    """The minimal case: two examples, same confidence, opposite correctness.

    Per-example integration gives 0.375 or 0.125 depending on order; there is only one
    reachable coverage (both admitted), so the answer must not depend on the order at all.
    """
    conf = torch.tensor([0.9, 0.9], dtype=torch.float64)
    metric = AURC()
    a = float(metric.compute(torch.tensor([0.0, 1.0], dtype=torch.float64), conf))
    b = float(metric.compute(torch.tensor([1.0, 0.0], dtype=torch.float64), conf))
    assert a == b


def test_compute_risk_coverage_still_returns_per_example_arrays():
    """The filtering lives in the metrics, not in the shared helper — callers rely on N."""
    conf = torch.tensor([0.9, 0.5, 0.5, 0.2])
    acc = torch.tensor([1.0, 0.0, 1.0, 0.0])
    risks, coverages, conf_sorted = compute_risk_coverage(acc, conf)
    assert len(risks) == len(coverages) == len(conf_sorted) == 4
