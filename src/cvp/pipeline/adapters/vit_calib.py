"""The CIFAR ViTs of the spec family (adapters/spec.py): the subtiny ViT on CIFAR-10 (generation
ivonnew_2_trainval100, 10 seeds) and the HF ViT-B/16 on CIFAR-100 (generation ivonnew, 5 seeds). Their SpecModels
carry what distribution_match_cifar10 / _cifar100.py and the MAP + T fit hard-coded: the T = 1 mask var_all_positions,
the paper CVP method's every-layer mask (cifar10 var_layer_noattn, 64 scales; cifar100 var_all_positions_full, 124),
today's fit names, the stored test reference and train teacher with their draws (cifar10: an MC-512 teacher that stores
its exact 256-draw prefix), the logit moments the port adds (`moments`: cifar10 at 256 draws from the pipeline's native
capture in native/, at 512 and on cifar100 from the producer's recapture of the same draws), and the draw chunk (cifar10
CHUNK 250, cifar100 125)."""
from pathlib import Path

from cvp.pipeline.adapters import spec_data as D
from cvp.pipeline.adapters.base import MCCapture
from cvp.pipeline.adapters.spec import SpecAdapter, SpecModel

C10 = "results/cifar10_vitsubtiny_ivon"    # the model folders; mc_capture/ and layer_match/ hold the producers'
C100 = "results/cifar100_vitb16_ivon"      # captures, native/ the pipeline's own teacher capture (capture --native_out)


def cifar10_moments(seed: int, mc: int) -> tuple[str, str]:
    if mc == 256:
        return f"{C10}/native/teacher_train_seed{seed}_mc256.npz", "pool"
    return f"{C10}/layer_match/teacher_seed{seed}_train_n40000_mc{mc}_lmom_fp.npz", "dataset"


MODELS = {
    "cifar10_vitsubtiny_ivon": SpecModel(spec="calib_spec_cifar10",
        tree=C10, n_classes=10,
        test_captures=lambda s: (MCCapture((f"{C10}/mc_capture/test_probs_seed{s}_a1.000000.npz",), 256,
            prefixes=False),),
        train_captures=lambda s: (MCCapture((f"{C10}/layer_match/teacher_seed{s}_train_n40000_mc512.npz",), 512),),
        moments=cifar10_moments,
        reference_kind="draws", test="positional", draw_chunk=250, mc_batch=256, score_batch=256, epoch_cap=80,
        pool=D.cifar10_pool, test_set=D.cifar10_test, stored_students=False,
        twin_globals={"CHECKPOINT_ROOT": Path("checkpoints/cifar10_vitsubtiny_ivon")},
        checkpoint="checkpoints/cifar10_vitsubtiny_ivon/seed{seed}/checkpoint.pt"),
    "cifar100_vitb16_ivon": SpecModel(spec="calib_spec_cifar100", tree=C100,
        n_classes=100,
        test_captures=lambda s: (MCCapture((f"{C100}/mc_capture/test_mean_seed{s}_mc256.npz",), 256,
            prefixes=False),),
        train_captures=lambda s: (MCCapture((f"{C100}/layer_match/teacher_seed{s}_train_mc256_n20000.npz",),
            256),),
        moments=lambda s, mc: (f"{C100}/layer_match/teacher_seed{s}_train_mc{mc}_n20000_lmom_fp.npz",
            "dataset"),
        reference_kind="mean", test="positional", draw_chunk=125, mc_batch=64, score_batch=64, epoch_cap=20,
        pool=D.cifar100_pool, test_set=D.cifar100_test,
        twin_globals={"VARIANCE_SOURCE": "ivon", "CHECKPOINT_ROOT": Path("checkpoints/cifar100_vitb16_ivon")},
        checkpoint="checkpoints/cifar100_vitb16_ivon/seed{seed}/checkpoint.pt"),
}


def build(model: str, arg) -> SpecAdapter:
    return SpecAdapter(model, MODELS[model])
