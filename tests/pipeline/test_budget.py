"""The budget methods (Fig. 5 / 16) against the size-sweep protocol they reproduce (the oracle subset_ids / caps
below): the nested fit rows and the epoch caps (and the cap rule's refit at a 20000-image reference)
on the real pool sizes (CIFAR 50k, Tiny ImageNet 100k, the ViTs' 40k train split, ImageNet's 10k train_subset), and
the budget group's names. CPU, no data: the pool is a range of its size."""
from pathlib import Path

import numpy as np
import pytest

from cvp.pipeline import fitting as FIT, methods as M
from cvp.pipeline.adapters.base import BUDGET_METHODS, ModelAdapter

POOLS = (50000, 100000, 40000, 10000)
FIT_N, HOLDOUT, SPLIT_SEED = 10000, 0.2, 0   # the 10k fit pool: its draw and its 80/20 fit / holdout split
SUBSET_SEED, REF_N = 0, 10000                # the nested subsets' permutation; the pool size the caps are set for


def subset_ids(n_train: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The oracle: (fit ids of pool size n, the 10k pool's holdout ids), a prefix of one seeded permutation of the 10k
    pool's fit part."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_train)[:FIT_N]
    n_hold = round(FIT_N * HOLDOUT)
    fit_ids, hold_ids = np.sort(perm[n_hold:]), np.sort(perm[:n_hold])
    k = round((1 - HOLDOUT) * n)
    return np.sort(np.random.default_rng(SUBSET_SEED).permutation(fit_ids)[:k]), hold_ids


def caps(n: int) -> tuple[int, int]:
    """The oracle: (temperature, LoRA) epoch caps at pool size n, the 10k caps x REF_N / n."""
    return round(FIT.TEMP_EPOCHS * REF_N / n), round(FIT.LORA_EPOCHS * REF_N / n)


class Pool(ModelAdapter):
    model, n_classes, budget_methods = "pool", 10, BUDGET_METHODS

    def __init__(self, n_train: int, cvp_placement: str = "all_sites"):
        self.n_train, self.cvp_placement = n_train, cvp_placement

    def train_images(self, seed: int):
        return range(self.n_train)

    def dir(self) -> Path:
        return Path("/nonexistent/budget_test")   # no fit file: fit_name stays the first fit's stem


@pytest.mark.parametrize("n_train", POOLS)
@pytest.mark.parametrize("n", M.BUDGETS)
def test_split_and_caps_equal_the_size_sweep(n_train: int, n: int):
    ad = Pool(n_train)
    want_fit, want_hold = subset_ids(n_train, n)
    for name in ("cvp_layer", "streamlining", "bdk", "ledd", "pend2", "map_T", "map_VS"):
        fit, hold = M.method(f"{name}_n{n}").adapter(ad).fit_split(0)
        assert np.array_equal(fit, want_fit) and np.array_equal(hold, want_hold), name
    temp, lora = caps(n)
    cvp = M.method(f"cvp_layer_n{n}")
    assert cvp.cap(ad) == temp and M.method(f"streamlining_n{n}").cap(ad) == temp
    assert all(M.method(f"{s}_n{n}").cap(ad) == lora for s in ("bdk", "ledd", "pend2"))
    assert cvp.stage(True).cap(ad) == round(FIT.TEMP_EPOCHS * 20000 / n)   # the cap rule's refit (--ref_n 20000)


def test_budget_names_and_files():
    ad, vit = Pool(50000), Pool(40000, "layer_noattn")
    assert M.budget(ad)[:4] == ("cvp_layer_n100", "cvp_layer_n300", "cvp_layer_n1000", "cvp_layer_n3000")
    assert M.budget(vit)[0] == "cvp_layer_noattn_n100"
    assert [a.name for a in M.resolve(["budget"], ad)] == list(M.budget(ad))
    assert M.method("cvp_layer_n100").fit_name(ad, 0) == "cvp_layer_n100_rr1113"   # the budget fits' file names
    assert M.method("cvp_layer_noattn_n300").fit_name(vit, 0) == "cvp_layer_noattn_n300_rr1113"
    assert M.method("pend2_n100").fit_name(ad, 0) == "pend2_n100_pf"
    assert M.method("bdk_n100").fit_name(ad, 0) == "bdk_n100"
    assert M.resolve(["budget"], ModelAdapter()) == []   # budget_methods () by default


class OwnSplit(Pool):
    """An adapter with its own fit split (the spec family's map_t pool split), 8000 / 2000 rows of 20000."""

    def __init__(self):
        super().__init__(20000)

    def fit_split(self, seed: int):
        return np.arange(8000) * 2, np.arange(8000, 10000) * 2


def test_budget_on_an_own_split():
    """_n<N> methods on an adapter's own fit split only with own_split_budget; then nested subsets of that split."""
    ad = OwnSplit()
    with pytest.raises(NotImplementedError):
        M.method("cvp_layer_n300").adapter(ad)
    ad.own_split_budget = True
    full_fit, full_hold = ad.fit_split(0)
    prev = set()
    for n in M.BUDGETS:
        fit, hold = M.method(f"cvp_n{n}").adapter(ad).fit_split(0)
        assert len(fit) == round(0.8 * n) and np.array_equal(hold, full_hold) and set(fit) <= set(full_fit)
        assert prev <= set(fit)
        prev = set(fit)
