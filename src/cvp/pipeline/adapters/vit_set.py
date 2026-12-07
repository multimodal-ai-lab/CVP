"""One CIFAR-100 ViT from scratch (env CVP_VIT at import: vitti4 = ViT-Ti/4, the default, or vits4 = ViT-S/4): its
checkpoint, posterior, data and CVP twin. adapters/vit.py loads a private copy per model (load_hook).

    model       ivon-experiments' posteriors/train_map.py --model vitti4_cifar100 --optimizer ivon: the subtiny
                VisionTransformer family at img 32, patch 4, d 192, depth 12, 3 heads, MLP ratio 4, 100 classes;
                checkpoints checkpoints/cifar100_vitti4_ivon/seed<N>/checkpoint.pt ({model, optimizer, meta})
    posterior   var = 1 / (ess (hess + wd)) of the saved IVON param groups, the groups rebuilt by
                cvp.models.ivon_checkpoints.ivon_param_groups (the training order); the MC draws go through
                FlatSampler over them
    twin        the converter's twin (adapters/vit.py) of `load`'s network and its variances (plain_variances)
    rules       cvp = exact GELU + mf LayerNorm + sampled softmax; streamlining = delta GELU + linear LN + probit;
                act / norm / out = streamlining with that one rule swapped for CVP's (the rule ablation)
    data        cvp.data "cifar100" (32 px, setup(<training seed>)): the model's own 40k TRAIN split (80/20 of the
                50k, seeded by the training seed) and the 10k test set, both through the EVAL transform; an image's
                id is its row in that split
    LoRA        every attn.qkv / attn.proj / ffn.fc1 / ffn.fc2 and the head
"""


import os
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset

from cvp.data.base import task_data
from cvp.models.cvp.config import FinalSoftmaxApproximation
from cvp.models.ivon_checkpoints import ivon_param_groups
from cvp.models.networks import VisionTransformer
from cvp.pipeline.adapters.base import write_maps
from cvp.pipeline.config import REPO

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

DATASET      = "cifar100"
# The model: env CVP_VIT (default vitti4) picks one of VITS (vits4 = ViT-S/4, d 384 / 6 heads).
VITS = {   # name -> (trainer tag, checkpoint dir, VisionTransformer kwargs)
    "vitti4": ("vitti4_cifar100", "cifar100_vitti4_ivon", {"d": 192, "h": 3}),
    "vits4": ("vits4_cifar100", "cifar100_vits4_ivon", {"d": 384, "h": 6}),
}
MODEL        = os.environ.get("CVP_VIT", "vitti4")
TAG          = VITS[MODEL][0]
CKPT         = REPO / "checkpoints" / VITS[MODEL][1] / "seed{seed}" / "checkpoint.pt"
ARCH         = {"img": 32, "p": 4, "c": 3, "nc": 100, "depth": 12, "r": 4, **VITS[MODEL][2]}   # the trainer's TAG
WEIGHT_DECAY = 1e-4                  # the IVON recipe's weight decay (both tags)
N_TRAIN      = 40000                 # the 80 % train split of the 50k
N_TEST       = 10000
LORA_PATTERNS = ("attn.qkv", "attn.proj", "ffn.fc1", "ffn.fc2", "head")   # the students' "all" placement
RULES = {   # (layernorm, activation, final softmax); act / norm / out: Streamlining with ONE rule swapped for CVP's
    "cvp": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING),
    "streamlining": ("linear", "delta", FinalSoftmaxApproximation.PROBIT),
    "act": ("linear", "exact", FinalSoftmaxApproximation.PROBIT),
    "norm": ("mf", "delta", FinalSoftmaxApproximation.PROBIT),
    "out": ("linear", "delta", FinalSoftmaxApproximation.SAMPLING),
    # noact / nonorm / noout: CVP with ONE rule swapped back to Streamlining's
    "noact": ("mf", "delta", FinalSoftmaxApproximation.SAMPLING),
    "nonorm": ("linear", "exact", FinalSoftmaxApproximation.SAMPLING),
    "noout": ("mf", "exact", FinalSoftmaxApproximation.PROBIT),
    # attention ablation: CVP's rules with another attention strategy than CVP's value_only (the
    # attention map from the means, the value variance propagated); a 4th element is the AttentionVarianceStrategy
    "attdet": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "deterministic"),     # no variance through attention
    "attdelta": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "delta"),          # score variance, delta softmax
    "attprobit": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "score_probit"),  # probit-corrected map
    "attprobitd": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "score_probit_delta"),   # + map variance
    "attqlin": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "query_lin"),       # noisy-query linearisation
    # pooled-input value map (opt-in): value_only with the weight and bias noise that all tokens share
    # counted exactly (attention.value_cross_covariance); a 5th element is attention_value_covariance
    "attpv": ("mf", "exact", FinalSoftmaxApproximation.SAMPLING, "value_only", True),
}

# ══════════════════════════════════════════════════════════════════════════════

_CACHE: dict = {}


def configure(rule: str, n_draws: int = 1000) -> None:
    """The propagation rules and final softmax of `rule` on the global cvp_config."""
    ln, act, final, *attention = RULES[rule]
    write_maps(ln, act, attention[0] if attention else "value_only", attention_score_tier=2,
        attention_value_covariance=len(attention) > 1 and attention[1], final_softmax_method=final,
        final_softmax_samples=n_draws, mean_forward_mode=False)


class Images(Dataset):
    """(image, label) of preprocessed tensors held in memory."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x, self.y = x, y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x[i], int(self.y[i])


def images(seed: int, split: str) -> Images:
    """The training seed's TRAIN split or the test set through the eval transform (no augmentation), in row order."""
    key = (seed if split == "train" else None, split)
    if key not in _CACHE:
        dm = task_data("cifar100", batch_size=256, num_workers=0).setup(seed)
        ds = dm.with_preprocess(dm.train if split == "train" else dm.test, False)
        xs, ys = [], []
        for i in range(0, len(ds), 5000):
            b = ds[i:i + 5000]
            xs.append(b["pixel_values"]); ys.append(b["labels"])
        out = Images(torch.cat(xs), torch.cat(ys))
        if len(out) != (N_TRAIN if split == "train" else N_TEST):
            raise RuntimeError(f"seed {seed} {split}: {len(out)} images")
        _CACHE[key] = out
    return _CACHE[key]


def _checkpoint(seed: int) -> dict:
    ck = torch.load(str(CKPT).format(seed=seed), map_location="cpu", weights_only=False)
    meta = ck["meta"]
    if (meta["model"], meta["optimizer_name"], meta["seed"]) != (TAG, "ivon", seed):
        raise RuntimeError(f"seed {seed}: checkpoint is {meta['model']} / {meta['optimizer_name']} / {meta['seed']}")
    return ck


def load(dataset: str, model: str, seed: int, device: torch.device):
    """(MAP network, posterior) of one checkpoint; the posterior quacks like the IVON optimizer FlatSampler reads."""
    ck = _checkpoint(seed)
    net = VisionTransformer(**ARCH)
    net.load_state_dict(ck["model"])
    net = net.to(device).eval()
    groups = ivon_param_groups(net, TAG, WEIGHT_DECAY)
    saved = ck["optimizer"]["param_groups"]
    if len(saved) != len(groups):
        raise RuntimeError(f"seed {seed}: {len(saved)} saved IVON groups, ivon_param_groups builds {len(groups)}")
    post = []
    for g, s in zip(groups, saved):
        n = sum(p.numel() for p in g["params"])
        if len(s["params"]) != len(g["params"]) or s["hess"].numel() != n or s["weight_decay"] != g["weight_decay"]:
            raise RuntimeError(f"seed {seed}: saved group ({len(s['params'])} tensors, {s['hess'].numel()} hess, "
                f"wd {s['weight_decay']}) != rebuilt ({len(g['params'])}, {n}, wd {g['weight_decay']})")
        post.append({"params": g["params"], "param_names": g["param_names"], "ess": s["ess"], "hess": s["hess"],
            "weight_decay": s["weight_decay"]})
    return net, SimpleNamespace(param_groups=post)


def plain_variances(opt) -> dict:
    """{plain parameter name: posterior variance} of `load`'s posterior (the twin's variances)."""
    out = {}
    for g in opt.param_groups:
        off = 0
        for name, p in zip(g["param_names"], g["params"]):
            h = g["hess"][off:off + p.numel()].reshape(p.shape)
            out[name] = 1.0 / (g["ess"] * (h + g["weight_decay"]))
            off += p.numel()
    return out
