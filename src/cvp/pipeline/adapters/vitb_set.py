"""One of Streamlining's fine-tuned ViT-B/16 IVON sets (Li et al. 2025, Table 4 sets): its checkpoint, posterior, data
and CVP twin. adapters/vitb.py loads a private copy per set (load_hook; env CVP_SVIT names the set at import).

    model       ivon-experiments' posteriors/train_map.py --model vitb16_<dataset> --optimizer ivon,
                google/vit-base-patch16-224 at 224 px;
                scope last2 = suq_attn_last2_exact (SUQ's Bayesian set: value weights of blocks 10-11 + classifier, the
                trunk frozen and deterministic) or full (every weight); checkpoints <CKPT_DIR>/seed<N>/checkpoint.pt
    posterior   var = 1 / (ess (hess + wd)) of the saved IVON groups, rebuilt by ivon_param_groups after
                apply_finetune_scope (cvp.models.ivon_checkpoints, the training order); MC draws through FlatSampler
                over them
    twin        the converter's HF ViT twin (adapters/vitb.py) of `load`'s network and `variances` (zero outside the
                posterior)
    rules       cvp = exact GELU + mf LayerNorm + sampled softmax; streamlining = delta GELU + linear LN + probit
    data        SUQ's train / validation / test splits (DTD 1880 / 1880 / 1880 and RESISC45 18900 / 6300 / 6300, the
                official ones; the medical sets' SPLIT_SIZES), HF ViT eval preprocessing, no augmentation; an image's
                id is its row. The pipeline's train images (teacher, fits) are the whole train split, except on the
                medical sets: a seeded TRAIN_POOL subset (10000, the teacher's and the fits' budget), ids = rows of
                that subset

Env CVP_SVIT picks the set: dtd_last2 (default) / dtd_full / resisc45_last2 / resisc45_full / isic2019_full /
eyepacs_full.
"""

import os
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import ViTConfig

from cvp.data.base import task_data
from cvp.models.cvp.config import FinalSoftmaxApproximation
from cvp.models.ivon_checkpoints import N_CLASSES as TAG_CLASSES, apply_finetune_scope, ivon_param_groups
from cvp.models.vit_logits import ViTLogits
from cvp.pipeline.adapters.base import write_maps
from cvp.pipeline.config import REPO

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

SETS = {   # CVP_SVIT -> (trainer MODEL, trainer scope, checkpoint dir)
    "dtd_last2":          ("vitb16_dtd", "suq_attn_last2_exact", "checkpoints/dtd_vitb16_last2_ivon"),
    "dtd_full":           ("vitb16_dtd", "full", "checkpoints/dtd_vitb16_ivon"),
    "resisc45_last2":     ("vitb16_resisc45", "suq_attn_last2_exact", "checkpoints/resisc45_vitb16_last2_ivon"),
    "resisc45_full":      ("vitb16_resisc45", "full", "checkpoints/resisc45_vitb16_ivon"),
    "isic2019_full":      ("vitb16_isic2019", "full", "checkpoints/isic2019_vitb16_ivon"),   # medical
    "eyepacs_full":       ("vitb16_eyepacs", "full", "checkpoints/eyepacs_vitb16_ivon"),
}
NAME         = os.environ.get("CVP_SVIT", "dtd_last2")
TAG, SCOPE, _DIR = SETS[NAME]
DATASET      = NAME.rsplit("_", 1)[0]
MODEL        = f"vitb16_{NAME.rsplit('_', 1)[1]}"           # vitb16_last2 / vitb16_full
CKPT_DIR     = REPO / _DIR                                  # seed<N>/checkpoint.pt: the promoted grid / sweep winner
HF_ID        = "google/vit-base-patch16-224"
N_CLASSES    = TAG_CLASSES[TAG]
WEIGHT_DECAY = 1e-5 if SCOPE == "suq_attn_last2_exact" else 1e-4   # the IVON recipe's weight decay
SPLIT_SIZES  = {"dtd": (1880, 1880, 1880), "resisc45": (18900, 6300, 6300), "isic2019": (22799, 2532, 6191),
    "eyepacs": (35126, 10906, 42670)}
TRAIN_POOL   = {"isic2019": 10000, "eyepacs": 10000}   # train images the pipeline reads (seeded subset); absent = all
POOL_SEED    = 0                                        # the subset's draw (adapters.base.SPLIT_SEED's rule)
MC_BATCH     = 256                   # no-grad MC batch at 224 px
M_VALUES     = (1, 2, 4, 8, 16, 32, 50, 64, 128, 256)   # the curve, MC-50 (Streamlining's budget) added: 5 blocks
LORA_PATTERNS = ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2", "classifier")   # flops_table's LoRA count
RULES = {   # (layernorm, activation, final softmax)
    "cvp": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING),
    "streamlining": ("linear", "delta", FinalSoftmaxApproximation.PROBIT),
    # attention ablation: CVP's rules with an explicit attention variance
    # strategy as a 4th element (cvp itself: value_only, the attention map from the means)
    "attvo": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "value_only"),         # = cvp, its logit-scalar method
    "attdet": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "deterministic"),     # no variance through attention
    "attdelta": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "delta"),          # score variance, delta softmax
    "attprobit": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "score_probit"),  # probit-corrected map
    "attprobitd": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "score_probit_delta"),   # + map variance
    "attqlin": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "query_lin"),       # noisy-query linearisation
}

# ══════════════════════════════════════════════════════════════════════════════

_CACHE: dict = {}


def configure(rule: str, n_draws: int = 1000) -> None:
    """The propagation rules and final softmax of `rule` on the global cvp_config."""
    ln, act, final, *attention = RULES[rule]
    write_maps(ln, act, attention[0] if attention else "value_only", attention_score_tier=2,
        attention_value_covariance=False, final_softmax_method=final, final_softmax_samples=n_draws,
        mean_forward_mode=False)


def datamodule():
    if "dm" not in _CACHE:
        _CACHE["dm"] = task_data(TAG.removeprefix("vitb16_"), batch_size=MC_BATCH, num_workers=0).setup(0)
    return _CACHE["dm"]


class HFImages(Dataset):
    """(image, label) of one split through the eval preprocessing, decoded lazily in row order."""

    def __init__(self, ds, dm):
        self.ds, self.dm = ds, dm

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        b = self.dm.preprocess(self.ds[i:i + 1], train=False)
        return b["pixel_values"][0], int(b["labels"][0])


def images(split: str) -> HFImages:
    """train / validation / test of SUQ's split (the training seed does not move it); "train" is the TRAIN_POOL
    subset where the set has one."""
    dm = datamodule()
    ds = {"train": dm.train, "validation": dm.val, "test": dm.test}[split]
    want = SPLIT_SIZES[DATASET][("train", "validation", "test").index(split)]
    if len(ds) != want:
        raise RuntimeError(f"{DATASET} {split}: {len(ds)} images, expected {want}")
    if split == "train" and DATASET in TRAIN_POOL:
        ids = np.sort(np.random.default_rng(POOL_SEED).permutation(len(ds))[:TRAIN_POOL[DATASET]])
        ds = ds.select(ids.tolist())
    return HFImages(ds, dm)


def _checkpoint(seed: int) -> dict:
    ck = torch.load(CKPT_DIR / f"seed{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
    meta = ck["meta"]
    if (meta["model"], meta["finetune_scope"], meta["optimizer_name"]) != (TAG, SCOPE, "ivon"):
        raise RuntimeError(f"seed {seed}: checkpoint is {meta['model']} / {meta['finetune_scope']} / "
            f"{meta['optimizer_name']}, expected {TAG} / {SCOPE} / ivon")
    return ck


def load(dataset: str, model: str, seed: int, device: torch.device):
    """(MAP network, posterior) of one checkpoint; the posterior quacks like the IVON optimizer FlatSampler reads."""
    ck = _checkpoint(seed)
    net = ViTLogits(ViTConfig.from_pretrained(HF_ID, num_labels=N_CLASSES))
    net.load_state_dict(ck["model"])
    net = net.to(device).eval()
    apply_finetune_scope(net, TAG, SCOPE)
    groups = ivon_param_groups(net, TAG, WEIGHT_DECAY)
    saved = ck["optimizer"]["param_groups"]
    if len(saved) != len(groups):
        raise RuntimeError(f"seed {seed}: {len(saved)} saved IVON groups, ivon_param_groups builds {len(groups)}")
    post = []
    for g, s in zip(groups, saved):
        n = sum(p.numel() for p in g["params"])
        if (s["param_names"] != g["param_names"] or s["hess"].numel() != n
                or s["weight_decay"] != g["weight_decay"]):
            raise RuntimeError(f"seed {seed}: saved group ({len(s['params'])} tensors, {s['hess'].numel()} hess, "
                f"wd {s['weight_decay']}) != rebuilt ({len(g['params'])}, {n}, wd {g['weight_decay']})")
        post.append({"params": g["params"], "param_names": g["param_names"], "ess": s["ess"], "hess": s["hess"],
            "weight_decay": s["weight_decay"]})
    for p in net.parameters():
        p.requires_grad_(False)
    return net, SimpleNamespace(param_groups=post)


def plain_variances(opt) -> dict:
    """{HF parameter name: posterior variance} of `load`'s posterior."""
    out = {}
    for g in opt.param_groups:
        off = 0
        for name, p in zip(g["param_names"], g["params"]):
            h = g["hess"][off:off + p.numel()].reshape(p.shape)
            out[name] = (1.0 / (g["ess"] * (h + g["weight_decay"]))).cpu()
            off += p.numel()
    return out


def variances(net, post) -> dict:
    """{HF parameter name: posterior variance} of every parameter of `net` (`load`'s pair), zero outside the
    posterior."""
    pv = plain_variances(post)
    return {k: pv[k] if k in pv else torch.zeros_like(p, device="cpu") for k, p in net.named_parameters()}
