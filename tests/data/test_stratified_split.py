"""stratified_split draws exactly what the four per-spec copies drew.

The helper replaced one copy in each of the cifar10/cifar100/beitnlvr2/resnet50
specs. Those copies chose which examples a calibration-size sweep fits on, so a
changed draw would move published numbers without failing anything — this pins
the draw against the original algorithm, transcribed here verbatim.
"""

import random

import pytest

from cvp.data.base import stratified_split


def _original(items, labels, n, hold_frac, seed):
    """The pre-refactor body, kept as the reference implementation."""
    rng = random.Random(seed)
    by_class: dict = {}
    for it in items:
        by_class.setdefault(labels[it], []).append(it)
    classes = sorted(by_class)
    for c in classes:
        rng.shuffle(by_class[c])
    cursor = {c: 0 for c in classes}

    def take(k):
        base, rem = divmod(k, len(classes))
        out = []
        for j, c in enumerate(classes):
            m = base + (1 if j < rem else 0)
            out += by_class[c][cursor[c]: cursor[c] + m]
            cursor[c] += m
        rng.shuffle(out)
        return out

    n_hold = round(n * hold_frac) if hold_frac else 0
    return take(n - n_hold), (take(n_hold) if hold_frac else None)


CASES = [
    (10, 1000, 500, 0.2, 0),    # cifar10-shaped: 10 classes, positional items
    (100, 2000, 500, 0.2, 3),   # cifar100-shaped: many classes
    (2, 600, 200, 0.2, 1),      # nlvr2-shaped: binary labels
    (1000, 5000, 2000, 0.2, 0), # imagenet-shaped: classes >> budget slice
    (10, 1000, 500, 0.0, 0),    # early stopping off
    (50, 200, 20, 0.2, 7),      # budget smaller than the class count
]


@pytest.mark.parametrize("n_classes,n_items,n,hold,seed", CASES)
def test_matches_the_original_draw(n_classes, n_items, n, hold, seed):
    labels = [i % n_classes for i in range(n_items)]
    items = range(n_items)
    assert stratified_split(items, labels, n, hold, seed) == \
        _original(items, labels, n, hold, seed)


def test_fit_and_holdout_are_disjoint_and_sum_to_the_budget():
    labels = [i % 10 for i in range(1000)]
    fit, hold = stratified_split(range(1000), labels, 500, 0.2, 0)
    assert not set(fit) & set(hold)
    assert len(fit) + len(hold) == 500
    assert len(hold) == 100


def test_non_positional_items_are_supported():
    """resnet50 indexes by ImageNet id, not dataset position."""
    ids = [i * 7 + 3 for i in range(500)]
    labels = {i: i % 5 for i in ids}
    fit, hold = stratified_split(ids, labels, 100, 0.2, 0)
    assert set(fit) <= set(ids) and set(hold) <= set(ids)
    assert len(fit) == 80 and len(hold) == 20
