"""ImageNet ResNet-50 (ivon_200, split 0): checkpoint, data, train teacher and twin.

The MAP net and its IVON checkpoint come from cvp.models.loaders (resnet50_ivon), the ImageNet sets from
cvp.data.imagenet (D); the twin is the converter's (cvp.pipeline.convert, policy RN50: its four scale vectors). The
model has no capture step, only "port" (RN50Adapter.port). Its test reference and draws come from
experiments/ivon_resnet50/rn50_test_draws.py, its MC-m curve is the leave-block-out curve ("curve_loo"). Every TLU
uses CVP's SHIFT TLU rule (TLU_RULE).
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cvp.data import imagenet as D
from cvp.models.cvp.config import (
    ActivationMethod,
    FinalSoftmaxApproximation,
    LayerNormMethod,
    PoolMethod,
    config as cvp_config,
)
from cvp.models.loaders import ivon_var_dict, resnet50_ivon
from cvp.pipeline import placement as P
from cvp.pipeline.adapters.base import ModelAdapter, Resources
from cvp.pipeline.config import REPO

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

TLU_RULE = "shift"     # CVP's TLU rule (shift, as the published ResNet-50 rows cvp_shift_mf /
#                        cvp_layer_shift and the 12 CNNs); "exact": the exact TLU moments
TEACHER_SRC   = REPO / "results/imagenet_resnet50_ivon/layer_match/teacher_seed{seed}_train_n10000_mc256.npz"
TEACHER_COPY  = REPO / "results/imagenet_resnet50_ivon/teacher_train_seed{seed}_mc256.npz"
N_TRAIN       = 10000                 # the train_subset pool (10 per class)
N_TEST        = 40000                 # the split-0 test fold
LORA_PATTERNS = ("conv", "downsample.0", "fc")   # the LoRA students' "all" placement
MC_BATCH      = 128                   # no-grad batch at 224 px

# ══════════════════════════════════════════════════════════════════════════════

CHECKPOINT = "checkpoints/imagenet_resnet50_ivon"   # seed<N>/checkpoint.pt: the IVON paper's run (ivon_200)
N_BLOCKS = 16                         # ResNet-50: 3 + 4 + 6 + 3 bottlenecks
MOMENTS = "results/imagenet_resnet50_ivon/layer_match/teacher_seed{seed}_train_n10000_mc256_lmom.npz"   # the port's
CALIB_TREE = "results/imagenet_resnet50_ivon/labelled/ivon_200/split_0"   # calibrate.py's tree (rn50_step.sh TREE)
BUDGET_FIT = re.compile(r"cvp_layer_n(\d+)_rr1113(x2)?")   # the budget CVP fit stems adopt_fit serves
RULES = {   # (FRN rule, TLU rule, final softmax); the ablation sets as adapters/cnn.py RULES
    "cvp": ("mf", TLU_RULE, "sampling"),
    "streamlining": ("linear", "delta", "probit"),
    "act": ("linear", TLU_RULE, "probit"),       # act / norm / out: Streamlining with ONE rule swapped for CVP's
    "norm": ("mf", "delta", "probit"),
    "out": ("linear", "delta", "sampling"),
    "noact": ("mf", "delta", "sampling"),        # noact / nonorm / noout: CVP with ONE rule swapped back
    "nonorm": ("linear", TLU_RULE, "sampling"),
    "noout": ("mf", TLU_RULE, "probit"),
}


VECTORS = ("log_T", "log_T_post", "log_T_res", "log_T_out")
_CACHE: dict = {}


def configure_twin(layernorm: str, activation: str, final: str, n_draws: int) -> None:
    """The FRN, TLU and final-softmax rules and the max-pool mean_var map on cvp_config (read per forward call)."""
    cvp_config.layernorm_method = LayerNormMethod(layernorm)
    cvp_config.tlu_method = ActivationMethod(activation)
    cvp_config.maxpool_method = PoolMethod.MEAN_VAR
    cvp_config.final_softmax_method = FinalSoftmaxApproximation(final)
    cvp_config.final_softmax_samples = n_draws


class Images(Dataset):
    """(image, label) of a spec dataset that yields (image, label[, id])."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        img, label, *_ = self.ds[i]
        return img, label


def train_images() -> Images:
    """The train_subset in id order through the eval transform."""
    if "train" not in _CACHE:
        root = str(REPO / D.TRAIN_SUBSET_DIR)
        ds = D.TrainSubsetDataset(root, transform=D.imagenet_transform())
        if len(ds) != N_TRAIN or ds.ids != list(range(N_TRAIN)):
            raise RuntimeError(f"{root}: {len(ds)} images, ids not 0..{N_TRAIN - 1}")
        _CACHE["train"] = Images(ds)
    return _CACHE["train"]


def teacher_copy(seed: int) -> Path:
    """The id-ordered copy of the seed's MC-256 train teacher TEACHER_SRC, made on first use."""
    p = Path(str(TEACHER_COPY).format(seed=seed))
    if not p.exists():
        with np.load(str(TEACHER_SRC).format(seed=seed)) as z:
            q = z["question_id"]
            order = np.argsort(q)
            if not np.array_equal(q[order], np.arange(N_TRAIN)):
                raise RuntimeError(f"{TEACHER_SRC}: ids are not a permutation of 0..{N_TRAIN - 1}")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.stem + f".{os.getpid()}.tmp.npz")
            np.savez(tmp, question_id=q[order], probs=z["probs"][order].astype(np.float32),
                probs_f64=z["probs"][order].astype(np.float64), labels=z["labels"][order],   # probs_f64: the key the
                source=str(TEACHER_SRC).format(seed=seed))   # other models' teachers carry (the source is float16)
            tmp.rename(p)
    return p


class RN50Adapter(ModelAdapter):
    """The ResNet-50 adapter: fit_batch 32 x accum 8 (effective 256), num_workers 8, head_attr "fc".

        test set    the split-0 test fold (40,000 val images) in TEST_IDX order; test_ids are the val-file indices
        rules       RULES: the paper rule sets and the six ablation sets; their ablation fits come from calibrate.py
                    and are not adopted, so the fitted methods of the rules group read "no fit"
        budget      budget_methods: CVP and the MAP methods; adopt_fit turns a calibrate.py CVP fit (its own N-subset of
                    the pool, cap 20 x 10000 / N, batch 32, lr 0.01, the cap rule) into the fit file of
                    cvp_layer_n<N>; MAP + T / VS at N are fitted here
        sites       the four scale vectors (placement.rn50_sites); a Placement (any act of placement.ACTS)
                    compiles through convert.place_scales
    """
    head_attr = "fc"
    fit_batch = 32
    accum = 8
    num_workers = 8
    capture_steps = ("port",)
    bench_flops = "resnet50"
    map_sets = tuple(RULES)
    scale_acts = P.ACTS
    budget_methods = ("cvp", "map_T", "map_VS")   # ResNet-50's budget: CVP (calibrate.py fits, adopt_fit)

    def __init__(self, model: str):
        self.model = model
        self.n_classes = 1000
        self.lora_patterns = LORA_PATTERNS
        self.mc_batch = MC_BATCH
        self.resources_ = Resources(1, 80, {"capture": 4 * 8300, "fit": 10800, "map_t": 1200, "map_vs": 1800,
            "score": 14400})
        self._test = None

    def checkpoint(self, seed: int) -> Path:
        return REPO / CHECKPOINT / f"seed{seed}" / "checkpoint.pt"

    def load(self, seed: int, dev: torch.device):
        return resnet50_ivon(self.checkpoint(seed), dev)

    def train_images(self, seed: int):
        return train_images()

    def _test_idx(self) -> list:
        return json.loads((REPO / D.TEST_IDX).read_text())

    def test_images(self, seed: int):
        """The split-0 test fold in TEST_IDX order."""
        if self._test is None:
            labels = D.load_val_labels(REPO / D.VAL_LABELS)
            self._test = D.FlatDirDataset(str(REPO / D.VAL_DIR), labels, indices=self._test_idx(),
                transform=D.imagenet_transform())
            if len(self._test) != N_TEST:
                raise RuntimeError(f"test fold: {len(self._test)} images")
        return self._test

    def test_ids(self, seed: int) -> np.ndarray:
        return np.asarray(self._test_idx(), dtype=np.int64)

    def own_teacher_path(self, seed: int) -> Path:
        return self.dir() / f"teacher_train_seed{seed}_mc{self.teacher_draws}_ported.npz"

    def port(self, seed: int, dev: torch.device) -> None:
        """The published MC-256 train teacher (teacher_copy: its id-ordered copy) plus the logit moments
        and the official statistic of its _lmom capture (MOMENTS, another MC sample), into own_teacher_path."""
        from cvp.pipeline import cli, provenance as PV
        from cvp.pipeline.adapters.spec import teacher_moments
        dest = self.own_teacher_path(seed)
        if dest.exists():
            print(f"port: {dest.name} exists, skipping", flush=True)
            return
        src = teacher_copy(seed)
        with np.load(src) as z:
            t = {k: z[k] for k in z.files}
        t |= teacher_moments(REPO / MOMENTS.format(seed=seed), t["question_id"], t["probs"])
        t["provenance"] = json.dumps(PV.record("port.teacher", {"seed": seed}, None, {"source": src,
            "moments": REPO / MOMENTS.format(seed=seed)}, {"teacher": self.teacher_draws}))
        cli.save_npz(dest, **t, s_samples=self.teacher_draws)
        print(f"port: {dest.name} ({len(t['probs'])} pool rows)", flush=True)

    def curve_path(self, seed: int) -> Path:
        return self.dir() / f"test_ref_seed{seed}_mc{self.ref_draws}_draws_curve.json"

    def curve_key(self) -> str:
        return "curve_loo"

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        configure_twin(*RULES[rules], n_draws)

    def build_twin(self, seed: int, dev: torch.device, scales):
        from cvp.pipeline import convert as V
        net, opt = self.load(seed, dev)
        twin = V.convert(net.eval(), ivon_var_dict(net, opt), V.RN50, torch.zeros(1, 3, 224, 224, device=dev))
        return V.place_scales(twin, scales)

    def sites(self, seed: int) -> list[P.Site]:
        return P.rn50_sites(N_BLOCKS)

    def adopt_fit(self, seed: int, method: str):
        """A budget CVP fit stem (BUDGET_FIT): calibrate.py's fit (rn_rr1113_cvp_layer[x2]_distill at N: its four
        scale vectors, its validate_metrics record) in the pipeline's fit-file schema; None for any other method."""
        m = BUDGET_FIT.fullmatch(method)
        if m is None:
            return None
        n, run = int(m[1]), f"rn_rr1113_cvp_layer{m[2] or ''}_distill_calib{m[1]}_es5e10k_lr0.01_hold20"
        d = REPO / CALIB_TREE / f"seed{seed}"
        tf = d / "test_samples" / f"{run}__var_layer-train-calib_T.npz"
        if not tf.exists():
            return None, f"no calibrate.py fit {tf.relative_to(REPO)}"
        r = json.loads((d / "validate_metrics" / f"{run}.json").read_text())["var_layer-train-calib"]
        with np.load(tf) as z:
            state = {v: torch.as_tensor(z[v]) for v in VECTORS}
        rec = {k: r[k] for k in ("best_holdout_nll", "best_epoch", "stopped_epoch", "max_epochs", "hit_epoch_cap")} | {
            "lr": 0.01, "n_trainable": None, "best_at_first_check": r["best_epoch"] <= 1}
        flags = [f for f, on in (("best at first check", rec["best_at_first_check"]),
            ("hit epoch cap", rec["hit_epoch_cap"])) if on]
        return {"method": method, "grid": {0.01: rec}, "lr": 0.01, "flags": flags, "state": state, "size": n,
            "fit_images": round(0.8 * n), "fit_n": self.fit_n, "teacher": Path(r["teacher"]).name,
            "adopted_from": str(tf.relative_to(REPO)), "protocol": {"source": "calibrate.py, seeds_1119 rn50_step.sh",
            "epoch_cap": r["max_epochs"]}}, tf.name


def build(model: str, arg) -> RN50Adapter:
    return RN50Adapter(model)
