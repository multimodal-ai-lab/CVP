"""CPU checks of the one-place MC configuration per model: every adapter names its test reference, its train
teacher (and shards) and their draws once, and every consumer derives from it. The expected paths below are the
stored files' paths; at MC-128 the VQA catalogs resolve to the stored MC-128 captures."""
import copy

import pytest

from cvp.pipeline import adapters
from cvp.pipeline.adapters.base import MCCapture, pick
from cvp.pipeline.config import REPO


def rel(paths) -> list[str]:
    return [str(p.relative_to(REPO)) for p in paths]


def stored_capture(ad, seed: int, split: str) -> list:
    """The stored MC-128 capture of a set that the MC-256 completion combined (the adapter's catalogs at 128 draws)."""
    return (ad.train_capture if split == "train" else ad.test_capture)(seed, 128).paths()


def combined_path(ad, seed: int, split: str):
    """The combined MC-256 file beside the stored capture."""
    n = ad.cfg.n_test if split == "test" else ad.fit_n
    return stored_capture(ad, seed, split)[0].parent / f"teacher_seed{seed}_{split}_n{n}_mc256_combined.npz"


def test_pick_exact_then_prefix():
    a, b = MCCapture(("a.npz",), 128), MCCapture(("b.npz",), 256)
    c = MCCapture(("c.npz",), 256, prefixes=False)
    assert pick((a, c), 256) is c and pick((a, c), 128) is a and pick((b,), 128) is b
    assert b.key(256) == "probs" and b.key(128) == "probs_m128" and b.key(128, "mi") == "mi_m128"
    with pytest.raises(ValueError, match="without prefixes"):
        c.key(128)
    with pytest.raises(ValueError, match="no capture"):
        pick((c,), 128)
    with pytest.raises(ValueError, match="no capture"):
        pick((a,), 256)


VQA = {"vqav2_vilt_ivon": ("results/vqav2_vilt_ivon", (1, 2, 3, 4, 5), 100),
    "vqav2_beit3_ivon": ("results/vqav2_beit3_ivon", (1, 2, 3), 300)}


@pytest.mark.parametrize("model", VQA)
def test_vqa_current_mc(model):
    """MC-256: seed 1 the MC-256 capture, later seeds the combined files; the train teacher's 256 draws; the
    _m256 fits, the mc256 students and curve (the MC-256 switch's paths)."""
    folder, seeds, cap = VQA[model]
    ad = adapters.get(model)
    assert (ad.ref_draws, ad.teacher_draws) == (256, 256)
    for s in seeds:
        want = f"{folder}/layer_match/teacher_seed{s}_test_n20000_mc256{'' if s == 1 else '_combined'}.npz"
        assert rel([ad.reference_path(s)]) == [want] and ad.reference_key(s) == "probs"
        if model == "vqav2_vilt_ivon":
            train = [f"{folder}/layer_match/teacher_seed{s}_train_n{50000 if s == 1 else 20000}_mc256.npz"]
        else:
            train = [f"{folder}/layer_match/teacher_seed{s}_train_n10000_mc256_combined.npz"]
        assert rel(ad.teacher_sources(s)) == train and ad.teacher_key(s) == "probs"
        assert ad.curve_source(s) == f"{folder}/mc_curve_mc256_seed{s}.json"
    assert ad.student_run(2, "bdk") == f"mean_lora_distill_all_r16_n10000_e{cap}_es10k_mc256_test20k_probs"
    assert ad.student_run(2, "ledd") == (
        f"mean_lora_distill_all_r16_n10000_stugauss_ledd_hlr3e-05_mom128_e{cap}_es10k_mc256_test20k_probs")


@pytest.mark.parametrize("model", VQA)
def test_vqa_submitted_mc128(model):
    """At MC-128 the catalog gives the stored MC-128 captures and their 128-draw keys: what the scorers read before
    the switch, and what the MC-256 completion combined."""
    folder, seeds, _ = VQA[model]
    ad = adapters.get(model)
    for s in seeds:
        cap = ad.test_capture(s, 128)
        want = f"{folder}/layer_match/teacher_seed{s}_test_n20000_mc{256 if s == 1 else 128}.npz"
        assert list(cap.files) == [want] and cap.key(128) == ("probs_m128" if s == 1 else "probs")
        assert stored_capture(ad, s, "test") == [REPO / want]
        train = ad.train_capture(s, 128)
        if model == "vqav2_vilt_ivon":
            n = 50000 if s == 1 else 20000
            assert list(train.files) == [f"{folder}/layer_match/teacher_seed{s}_train_n{n}_mc256.npz"]
            assert train.key(128) == "probs_m128"
        elif s == 1:
            assert list(train.files) == [f"{folder}/layer_match/teacher_seed1_train_n10000_mc128.npz"]
        else:
            assert list(train.files) == [f"{folder}/layer_match/teacher_seed{s}_train_n10000_mc128.shard{i}of6.npz"
                for i in range(6)]
        assert stored_capture(ad, s, "train") == train.paths()
        if s > 1:
            assert combined_path(ad, s, "test") == ad.reference_path(s)
        if model == "vqav2_beit3_ivon":
            assert combined_path(ad, s, "train") == ad.teacher_sources(s)[0]


SPEC = {   # model -> (test reference, train teacher)
    "cifar10_vitsubtiny_ivon": (
        "results/cifar10_vitsubtiny_ivon/mc_capture/test_probs_seed{s}_a1.000000.npz",
        "results/cifar10_vitsubtiny_ivon/layer_match/teacher_seed{s}_train_n40000_mc512.npz"),
    "cifar100_vitb16_ivon": ("results/cifar100_vitb16_ivon/mc_capture/test_mean_seed{s}_mc256.npz",
        "results/cifar100_vitb16_ivon/layer_match/teacher_seed{s}_train_mc256_n20000.npz"),
    "nlvr2_beit3_ivon": ("results/nlvr2_beit3_ivon/mc_capture/partial_seed{s}_test_a1.000000.npz",
        "results/nlvr2_beit3_ivon/layer_match/teacher_seed{s}_train_n10000_mc256.npz"),
    "cifar100_vitb16_laplace": ("results/cifar100_vitb16_laplace/test_kron_seed{s}_mc256.npz",
        "results/cifar100_vitb16_laplace/layer_match/teacher_seed{s}_train_mc256_n20000_lmom_fp_spread_draws.npz"),
}


@pytest.mark.parametrize("model", SPEC)
def test_spec_models_keep_their_files(model):
    ref, teacher = SPEC[model]
    ad = adapters.get(model)
    tkey = "probs_m256" if model == "cifar10_vitsubtiny_ivon" else "probs"   # the MC-512 capture's 256-draw prefix
    for s in ad.seeds:
        assert rel([ad.reference_path(s)]) == [ref.format(s=s)] and ad.reference_key(s) == "probs"
        assert rel(ad.teacher_sources(s)) == [teacher.format(s=s)] and ad.teacher_key(s) == tkey
    assert ad.teacher_draws == ad.ref_draws == 256


def test_pipeline_file_names_follow_the_draws():
    """The pipeline's own capture names carry the adapter's draws (MC-256: today's names)."""
    ad = adapters.get("cifar10_resnet20_ivon")
    assert (ad.teacher_path(0).name, ad.testref_path(0).name, ad.curve_path(0).name, ad.draws_path(0).name) == (
        "teacher_train_seed0_mc256.npz", "test_ref_seed0_mc256.npz", "test_ref_seed0_mc256_curve.json",
        "test_ref_seed0_mc256_draws.npz")
    for m in adapters.ids():
        a = adapters.get(m)
        assert a.testref_path(a.seeds[0]).name == f"test_ref_seed{a.seeds[0]}_mc256.npz"


def test_the_table_chooses_the_teacher_file():
    """The model table's `teacher` is the file the fits read; capture and port write the adapter's own file."""
    ad = copy.copy(adapters.get("cifar100_vitti4_ivon"))
    ad.teacher = "teacher_train_seed{seed}_mc256.other.npz"
    assert ad.teacher_path(0).name == "teacher_train_seed0_mc256.other.npz"
    assert ad.own_teacher_path(0).name == "teacher_train_seed0_mc256.npz"
    for m in ("cifar10_resnet20_ivon", "cifar100_vitti4_ivon", "cifar10_vitsubtiny_ivon", "imagenet_resnet50_ivon"):
        a = adapters.get(m)
        assert a.teacher_path(a.seeds[0]) == a.own_teacher_path(a.seeds[0])


def test_teacher_moments_by_id(tmp_path):
    """The port's moments: rows by id, the official statistic checked, moments_absdiff 0 on the same draws; a missing
    row raises."""
    import numpy as np
    import torch

    from cvp.evaluation import heads
    from cvp.pipeline.adapters.spec import teacher_moments
    rng = np.random.default_rng(0)
    zt = torch.log_softmax(torch.as_tensor(rng.normal(size=(6, 8, 3))), -1)   # [rows, draws, classes]
    pbar, zm = zt.exp().mean(1), zt.mean(1)
    np.savez(tmp_path / "m.npz", question_id=np.arange(10, 16), probs=pbar.float().numpy(), probs_f64=pbar.numpy(),
        logit_mean=zm.float().numpy(), logit_var=zt.var(1, unbiased=False).float().numpy(),
        logit_normalisation="log_softmax", mkl_official=heads.member_kl(pbar, zm).numpy(), s_samples=8)
    ids = np.array([12, 10])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("cvp.pipeline.adapters.spec.REPO", tmp_path)
        out = teacher_moments(tmp_path / "m.npz", ids, pbar[[2, 0]].float().numpy())
        assert out["moments_absdiff"] == 0 and out["logit_normalisation"] == "log_softmax"
        assert np.array_equal(out["logit_mean"], zm[[2, 0]].float().numpy())
        with pytest.raises(RuntimeError, match="1 of 2 teacher rows missing"):
            teacher_moments(tmp_path / "m.npz", np.array([12, 99]), pbar[[2, 0]].float().numpy())
