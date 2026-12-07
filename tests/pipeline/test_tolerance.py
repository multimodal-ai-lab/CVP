"""CPU checks of the tolerance policy (cvp.pipeline.tolerance), replaying recorded real gaps."""
import re

import pytest

from cvp.pipeline import adapters, tolerance as TOL

# RESISC45 ViT-B/16 seed 0, L-EDD: the stored row vs the A100 rescore with another draw sequence, a subset of the
# shared metrics
RESISC45_LEDD = {
    "kl_to_mc": (0.026038696989417076, 0.026028262451291084),
    "conf_absdiff": (0.018457626923918724, 0.01844998635351658),
    "entropy_absdiff": (0.052520886063575745, 0.052499447017908096),
    "nll": (0.16051842272281647, 0.1605994999408722),
    "acc": (95.79364657402039, 95.80951929092407),
    "brier": (0.06793925911188126, 0.06795895844697952),
    "mi_pearson": (0.6792963147163391, 0.6790353059768677),
    "aurc": (0.35517212748527527, 0.3529770076274872),
    "ece": (2.2014646530151367, 2.2029764652252197),
    "C@0.005": (80.31745910644531, 80.53968811035156),
    "C@0.01": (89.41270446777344, 89.22222137451172),
    "mi_spearman": (0.9390236369234222, 0.9390236369234222),
    "flops_rel": (1.0000019677625398, 1.0000019677625398),
}
# DTD ViT-B/16 last-2 seed 0, CVP: the stored row vs the A100 rescore: about 1 %
DTD_LAST2_CVP = {
    "kl_to_mc": (0.018389908596873283, 0.01839282549917698),
    "conf_absdiff": (0.02126033417880535, 0.021047227084636688),
    "entropy_absdiff": (0.07375572621822357, 0.0730721652507782),
    "nll": (0.9347059726715088, 0.937046468257904),
    "acc": (73.1382966041565, 73.08510541915894),
    "brier": (0.36714640259742737, 0.3672867715358734),
    "aurc": (8.341024, 8.371051),
    "ece": (2.669008, 2.89912),
    "C@0.01": (27.5, 24.787233),
    "flops_rel": (2.621344, 2.614762),
}
LAPLACE_MAP_GAP = 0.0078   # cifar100_vitb16_laplace seed 1: port MAP vs test_kron_seed1_mc256.npz
RTX_MAP_GAP = 1.13e-5      # cifar10 preresnet110 seed 3 on an RTX PRO 6000 vs the A100 map_probs


def rows(pairs: dict) -> tuple[dict, dict]:
    return {k: a for k, (a, _) in pairs.items()}, {k: b for k, (_, b) in pairs.items()}


def test_resisc45_ledd_passes_new_draws_fails_same_gpu():
    old, new = rows(RESISC45_LEDD)
    assert not TOL.compare(old, new, "new_draws").bad
    assert set(TOL.compare(old, new, "same_gpu").bad) >= {"kl_to_mc", "acc", "aurc"}
    assert "aurc" in TOL.compare(old, new, "cross_gpu").bad   # the tail gates across GPU types


def test_new_draws_records_the_tail():
    old, new = rows(RESISC45_LEDD)
    c = TOL.compare(old, new, "new_draws")
    assert {"aurc", "ece", "C@0.005", "C@0.01", "mi_spearman"} <= set(c.gaps)
    assert "flops_rel" not in c.gaps
    assert c.worst == pytest.approx(abs(80.53968811035156 - 80.31745910644531) / 80.31745910644531)


def test_dtd_last2_fills_only_under_record():
    old, new = rows(DTD_LAST2_CVP)
    for regime in ("same_gpu", "cross_gpu", "new_draws"):
        assert TOL.compare(old, new, regime).bad, regime
    assert "nll" in TOL.compare(old, new, "new_draws").bad   # a core key moved by 2.3e-3
    rec = TOL.compare(old, new, "record")
    assert not rec.bad and rec.worst > 0.09


def test_laplace_map_passes_only_through_its_override():
    m = "cifar100_vitb16_laplace"
    assert LAPLACE_MAP_GAP > TOL.POLICIES["cross_gpu"].probs
    assert LAPLACE_MAP_GAP > TOL.probs_tol(m, "cross_gpu", "map")   # the override covers the port check only
    assert LAPLACE_MAP_GAP > TOL.probs_tol("cifar100_vitb16_ivon", "same_gpu", "port_map")
    for regime in ("same_gpu", "cross_gpu"):
        assert LAPLACE_MAP_GAP <= TOL.probs_tol(m, regime, "port_map")


def test_rtx_map_gap_passes_cross_gpu_fails_same_gpu():
    reg = TOL.regime(TOL.file_gpu("test_ref_seed3_mc256.npz"), "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert reg == "cross_gpu"
    assert RTX_MAP_GAP <= TOL.probs_tol("cifar10_preresnet110_ivon", reg)
    assert RTX_MAP_GAP > TOL.probs_tol("cifar10_preresnet110_ivon", "same_gpu")


def test_regime_from_gpu_types():
    assert TOL.regime(None, "NVIDIA A100-SXM4-80GB") == "same_gpu"   # unrecorded: the A100 of the ported rows
    assert TOL.regime("NVIDIA A100-SXM4-40GB", "A100") == "same_gpu"
    assert TOL.regime(TOL.file_gpu("results/cifar100_vitti4_ivon/teacher_train_seed0_mc256.npz"), "NVIDIA L40S") \
        == "same_gpu"   # tolerance.STORED_GPU
    assert TOL.file_gpu("results/cifar100_vitti4_ivon/test_ref_seed0_mc256.npz") == "A100"
    assert TOL.regime(None, "NVIDIA L40S") == "cross_gpu"
    assert TOL.regime(None, "NVIDIA A100-SXM4-80GB", same_draws=False) == "new_draws"
    with pytest.raises(RuntimeError, match="the draws differ"):
        TOL.probs_tol("cifar10_resnet20_ivon", "new_draws", "mean")


def test_same_gpu_mi_spearman_is_ten_times_looser():
    """score's former repro rule: every metric 1e-5 relative, mi_spearman 1e-4."""
    assert not TOL.compare({"mi_spearman": 0.9, "nll": 0.5}, {"mi_spearman": 0.9 + 9e-5, "nll": 0.5 + 9e-6},
        "same_gpu").bad
    assert set(TOL.compare({"mi_spearman": 0.9, "nll": 0.5}, {"mi_spearman": 0.9 + 1.1e-4, "nll": 0.5 + 1.1e-5},
        "same_gpu").bad) == {"mi_spearman", "nll"}


@pytest.mark.parametrize("o", TOL.OVERRIDES, ids=lambda o: f"{o.model}:{o.check}")
def test_override_names_a_real_model_and_check(o):
    assert o.model in adapters.ids() and o.check in TOL.CHECKS
    assert o.tol > 0 and o.why and re.fullmatch(r"\d{4}-\d{2}-\d{2}", o.date)


def test_new_draws_accuracy_allows_a_few_flipped_images():
    """DTD ViT-B's CVP row under new draws: 3 of 1,880 test images flipped (0.7750 -> 0.7734)."""
    old, new = {"acc": 0.7749999761581421}, {"acc": 0.7734042406082153}
    assert not TOL.compare(old, new, "new_draws", n_test=1880).bad
    assert "acc" in TOL.compare(old, new, "new_draws", n_test=10000).bad
    assert "acc" in TOL.compare(old, new, "cross_gpu", n_test=1880).bad
