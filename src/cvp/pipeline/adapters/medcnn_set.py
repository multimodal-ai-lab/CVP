"""One medical ResNet-18 (trained from scratch with IVON): its checkpoint, posterior, data and CVP twin.
adapters/medcnn.py loads a private copy per set (load_hook; env CVP_MEDCNN names the set at import). The data protocol
is the ViT-B/16 medical sets' own (vitb_set: SPLIT_SIZES, the seeded TRAIN_POOL of 10,000 train images, the MC-m
budgets), so the two backbones' results are comparable row for row.

    model       ivon-experiments' posteriors/train_map.py --model resnet18_<dataset> --optimizer ivon (resnet18_224:
                FRN + TLU, 224 px, from scratch, every weight Bayesian); checkpoints <CKPT_DIR>/seed<N>/checkpoint.pt
    posterior   var = 1 / (ess (hess + wd)) of the saved IVON group, rebuilt by ivon_param_groups
                (cvp.models.ivon_checkpoints); MC draws through FlatSampler over it
    twin        the converter's CNN twin (adapters/cnn.py convert_twin): 21 base sites, 71 sites in all
    rules       adapters/cnn.py RULES (cvp = shift TLU + mf FRN + sampled softmax, streamlining = delta TLU + linear FRN +
                probit), max-pool mean_var under both (the published ResNet-50 CVP's)
    data        data/<dataset>/hf through cvp.data's "cnn" transform (eval side: resize to 224, ImageNet
                normalisation, no augmentation); an image's id is its row (train: its row in the TRAIN_POOL subset)

Env CVP_MEDCNN picks the set (SETS).
"""

import os
from types import SimpleNamespace

import numpy as np
import torch

from cvp.data.base import task_data
from cvp.models.cvp.config import PoolMethod, config as cvp_config
from cvp.models.ivon_checkpoints import N_CLASSES as TAG_CLASSES, ivon_param_groups, resnet18_224
from cvp.pipeline.adapters import cnn as C, vitb_set as VC
from cvp.pipeline.config import REPO

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

SETS = {   # CVP_MEDCNN -> (trainer MODEL, checkpoint dir, model name in the results dir)
    "isic2019":       ("resnet18_isic2019", "checkpoints/isic2019_resnet18_ivon", "resnet18"),
    "eyepacs":        ("resnet18_eyepacs", "checkpoints/eyepacs_resnet18_ivon", "resnet18"),
}
NAME         = os.environ.get("CVP_MEDCNN", "isic2019")
TAG, _DIR, MODEL = SETS[NAME]
DATASET      = NAME.split("_")[0]
CKPT_DIR     = REPO / _DIR                                  # seed<N>/checkpoint.pt: the promoted sweep winner
N_CLASSES    = TAG_CLASSES[TAG]
MC_BATCH     = 256                   # no-grad MC batch at 224 px
LORA_PATTERNS = ("conv", "downsample.0", "fc")   # the LoRA students' modules: every conv + the head

# ══════════════════════════════════════════════════════════════════════════════

_CACHE: dict = {}


def configure(rule: str, n_draws: int = 1000) -> None:
    """adapters/cnn.py's rule set (TLU, FRN, final softmax), plus the published ResNet-50 CVP's max-pool rule under every set."""
    C.configure(rule, n_draws)
    cvp_config.maxpool_method = PoolMethod.MEAN_VAR


def datamodule():
    if "dm" not in _CACHE:
        _CACHE["dm"] = task_data(DATASET, transform="cnn", batch_size=MC_BATCH, num_workers=0).setup(0)
    return _CACHE["dm"]


def images(split: str) -> VC.HFImages:
    """train / validation / test through the eval transform; "train" is vitb_set's TRAIN_POOL subset."""
    dm = datamodule()
    ds = {"train": dm.train, "validation": dm.val, "test": dm.test}[split]
    want = VC.SPLIT_SIZES[DATASET][("train", "validation", "test").index(split)]
    if len(ds) != want:
        raise RuntimeError(f"{DATASET} {split}: {len(ds)} images, expected {want}")
    if split == "train":
        ids = np.sort(np.random.default_rng(VC.POOL_SEED).permutation(len(ds))[:VC.TRAIN_POOL[DATASET]])
        ds = ds.select(ids.tolist())
    return VC.HFImages(ds, dm)


def _checkpoint(seed: int) -> dict:
    ck = torch.load(CKPT_DIR / f"seed{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
    meta = ck["meta"]
    if (meta["model"], meta["optimizer_name"]) != (TAG, "ivon"):
        raise RuntimeError(f"seed {seed}: checkpoint is {meta['model']} / {meta['optimizer_name']}, expected {TAG} / ivon")
    return ck


def load(dataset: str, model: str, seed: int, device: torch.device):
    """(MAP network, posterior) of one checkpoint; the posterior quacks like the IVON optimizer FlatSampler and
    the variance builder read."""
    ck = _checkpoint(seed)
    net = resnet18_224(N_CLASSES)
    net.load_state_dict(ck["model"])
    net = net.to(device).eval()
    groups = ivon_param_groups(net, TAG, ck["meta"]["recipe"]["weight_decay"])
    saved = ck["optimizer"]["param_groups"]
    if len(saved) != len(groups):
        raise RuntimeError(f"seed {seed}: {len(saved)} saved IVON groups, ivon_param_groups builds {len(groups)}")
    post = []
    for g, s in zip(groups, saved):
        n = sum(p.numel() for p in g["params"])
        if s["param_names"] != g["param_names"] or s["hess"].numel() != n or s["weight_decay"] != g["weight_decay"]:
            raise RuntimeError(f"seed {seed}: saved group ({len(s['params'])} tensors, {s['hess'].numel()} hess, "
                f"wd {s['weight_decay']}) != rebuilt ({len(g['params'])}, {n}, wd {g['weight_decay']})")
        post.append({"params": g["params"], "param_names": g["param_names"], "ess": s["ess"],
            "hess": s["hess"].to(device), "weight_decay": s["weight_decay"]})
    for p in net.parameters():
        p.requires_grad_(False)
    return net, SimpleNamespace(param_groups=post)
