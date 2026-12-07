"""The vision-language models of the spec family: BEiT-3 on NLVR2, ViLT and BEiT-3 on VQAv2.

NLVR2 has a 2-way softmax; the two VQA models have the per-answer sigmoid head over 3,129 answers. Inputs are dicts
(adapters.base.Inputs), and the twins (convert_hf.hf_vlm) return the logit pair. Each SpecModel holds the fit names, the
references and their draw chunks. The port adds the logit moments of the producers' _lmom captures, another MC sample
than the teacher's probs. The VQA models' MC count is ref_draws / teacher_draws in the model table; the catalogs
vqa_test, vilt_train and beit3_train list every stored capture, and pick() resolves them. L-EDD's logit-moment target
stays the MC-128 _lmom capture.
"""
from functools import partial
from pathlib import Path

from cvp.pipeline.adapters import spec_data as D
from cvp.pipeline.adapters.base import MCCapture
from cvp.pipeline.adapters.spec import SpecAdapter, SpecModel
from cvp.pipeline.config import UNILM_IVON

NLVR2 = "results/nlvr2_beit3_ivon"   # the model folders; mc_capture/ and layer_match/ hold the producers' captures
VILT_DIR = "results/vqav2_vilt_ivon"
BEIT3_DIR = "results/vqav2_beit3_ivon"
VQA_N = 20000   # test questions of the VQA captures (distill_teacher_<model>.py --split test --n; streamlining_level)
VILT = "dandelin/vilt-b32-finetuned-vqa"   # the processors of the VQA sets (cvp.data.vqa)
BEIT3_VQA = "Raghavan/beit3_base_patch16_480_vqa"
VILT_ROOT = "checkpoints/vqav2_vilt_ivon"   # the trainval retrain (its last epoch, 12)


def vqa_test(folder: str):
    """seed -> the 20k-question test captures of distill_teacher_<model>.py (seed 1: MC-256; later seeds MC-128) and
    the MC-256 completion of the later seeds' (full budget only)."""
    def captures(seed: int) -> tuple:
        stem = f"{folder}/layer_match/teacher_seed{seed}_test_n{VQA_N}"
        if seed == 1:
            return (MCCapture((f"{stem}_mc256.npz",), 256),)
        return (MCCapture((f"{stem}_mc128.npz",), 128),
            MCCapture((f"{stem}_mc256_combined.npz",), 256, prefixes=False))
    return captures


def vilt_train(seed: int) -> tuple:
    """ViLT's train teachers: one MC-256 capture per seed (seed 1 over 50k pool questions, later seeds 20k)."""
    n = 50000 if seed == 1 else 20000
    return (MCCapture((f"{VILT_DIR}/layer_match/teacher_seed{seed}_train_n{n}_mc256.npz",), 256),)


def beit3_train(seed: int) -> tuple:
    """BEiT-3's train teachers: the MC-128 capture (seeds 2-3 in six row shards) and the MC-256 completion's
    combination."""
    stem = f"{BEIT3_DIR}/layer_match/teacher_seed{seed}_train_n10000"
    stored = ((f"{stem}_mc128.npz",) if seed == 1 else tuple(f"{stem}_mc128.shard{i}of6.npz" for i in range(6)))
    return MCCapture(stored, 128), MCCapture((f"{stem}_mc256_combined.npz",), 256, prefixes=False)


def vqa_moments(folder: str):
    """(seed, mc) -> the MC-128 raw-logit moments of the 10k pool questions (another sample than the MC-256 teacher;
    the L-EDD target of today's VQA students), keyed by question id."""
    return lambda seed, mc: (f"{folder}/layer_match/teacher_seed{seed}_train_n10000_mc128_lmom.npz", "dataset")


def student_runs(cap: int) -> dict:
    """The VQA students' runs on the MC-{mc} teacher (distill_lora_<model>.py --s {mc} --tag mc{mc}, rank 16 on every
    linear, n = 10000, the first seed's lrs: LoRA 1e-4, L-EDD head 3e-5 with --moments_file the MC-128 _lmom
    capture)."""
    return {"bdk": f"mean_lora_distill_all_r16_n10000_e{cap}_es10k_mc{{mc}}_test20k_probs",
        "ledd": f"mean_lora_distill_all_r16_n10000_stugauss_ledd_hlr3e-05_mom128_e{cap}_es10k_mc{{mc}}_test20k_probs"}


MODELS = {
    "nlvr2_beit3_ivon": SpecModel(spec="calib_spec_beitnlvr2", tree=NLVR2,
        n_classes=2,
        test_captures=lambda s: (MCCapture((f"{NLVR2}/mc_capture/partial_seed{s}_test_a1.000000.npz",), 256,
            prefixes=False),),
        train_captures=lambda s: (MCCapture((f"{NLVR2}/layer_match/teacher_seed{s}_train_n10000_mc256.npz",), 256),),
        moments=lambda s, mc: (f"{NLVR2}/layer_match/teacher_seed{s}_train_n10000_mc{mc}_lmom.npz", "dataset"),
        reference_kind="draws", test="positional", vlm=True, draw_chunk=1000, mc_batch=32, score_batch=32,
        pool=D.nlvr2_pool, test_set=D.nlvr2_test,
        twin_globals={"CHECKPOINT_ROOT": UNILM_IVON / "beit3" / "checkpoints",   # the arm15 IVON2 retrain
            "CKPT_TEMPLATE": "b3b_nlvr2_arm15_ivon2_seed{s}/checkpoint-best_objective.pth"}),
    "vqav2_vilt_ivon": SpecModel(spec="calib_spec_viltvqa", tree=VILT_DIR,
        n_classes=3129,
        test_captures=vqa_test(VILT_DIR), train_captures=vilt_train,
        moments=vqa_moments(VILT_DIR), reference_kind="vqa",
        test="vqa_subset", n_test=VQA_N, head="sigmoid", vlm=True, draw_chunk=100, mc_batch=64, score_batch=64,
        students=student_runs(100), curve=f"{VILT_DIR}/mc_curve_mc{{mc}}_seed{{seed}}.json",
        pool=partial(D.vqa_pool, VILT, 60000), test_set=partial(D.vqa_test, VILT, VQA_N),
        twin_globals={"MODEL_ROOT": Path(VILT_ROOT), "OPTIMIZER_ROOT": Path(VILT_ROOT), "CKPT_SUBDIR": "epoch12"}),
    "vqav2_beit3_ivon": SpecModel(spec="calib_spec_beitvqa", tree=BEIT3_DIR,
        n_classes=3129,
        test_captures=vqa_test(BEIT3_DIR), train_captures=beit3_train, moments=vqa_moments(BEIT3_DIR),
        reference_kind="vqa", test="vqa_subset",
        n_test=VQA_N, head="sigmoid", vlm=True, draw_chunk=100, mc_batch=16, score_batch=16, fit_batch=16, accum=16,
        students=student_runs(300), curve=f"{BEIT3_DIR}/mc_curve_mc{{mc}}_seed{{seed}}.json",
        pool=partial(D.vqa_pool, BEIT3_VQA, None), test_set=partial(D.vqa_test, BEIT3_VQA, VQA_N)),
}


class VLMAdapter(SpecAdapter):
    modality_tie = True

    def __init__(self, model: str):
        super().__init__(model, MODELS[model])
        if self.head == "sigmoid":   # Proxy-EnD2 has no sigmoid version (reports.NOT_APPLICABLE)
            self.methods = tuple(a for a in self.methods if a != "pend2")


def build(model: str, arg) -> VLMAdapter:
    return VLMAdapter(model)
