"""ViT-Ti/4 and ViT-S/4 on CIFAR-100 (posteriors/train_map.py IVON checkpoints): a private copy of adapters/vit_set per
model (its CVP_VIT choice is read at import), its functions called with explicit seeds.

Contained global state: configure writes cvp_config.

Twin and sites: the converter's twin (cvp.pipeline.convert, policy VIT) of vit_set.load's MAP network and its
variances (vit_set.plain_variances), its 11n + 4 layout (placement.vit_sites); a Placement (any act of placement.ACTS)
compiles through convert.place_scales.
"""
from pathlib import Path

import torch

from cvp.pipeline import capture_files as CAP, placement as P
from cvp.pipeline.adapters import load_hook
from cvp.pipeline.adapters.base import BUDGET_METHODS, ModelAdapter, Resources

RESOURCES = {"vitti4": Resources(1, 40, {"capture": 1800, "fit": 1200, "map_t": 120, "map_vs": 180, "score": 1800}),
    "vits4": Resources(1, 40, {"capture": 3600, "fit": 2400, "map_t": 180, "map_vs": 240, "score": 3600})}


class ViTAdapter(ModelAdapter):
    def __init__(self, model: str, name: str):
        self.model, self.name = model, name
        self.H = load_hook("vit_set", "CVP_VIT", name)
        self.n_classes = self.H.ARCH["nc"]
        self.head_attr = "head"
        self.lora_patterns = self.H.LORA_PATTERNS
        self.mc_batch = CAP.BATCH[self.H.DATASET]
        self.bench_flops = f"{self.H.DATASET}_{name}"   # the bench FLOP cells' model name
        self.map_sets = tuple(self.H.RULES)
        self.scale_acts = P.ACTS
        self.budget_methods = BUDGET_METHODS
        self.resources_ = RESOURCES[name]

    def checkpoint(self, seed: int) -> Path:
        return Path(str(self.H.CKPT).format(seed=seed))

    def load(self, seed: int, dev: torch.device):
        return self.H.load(self.H.DATASET, self.H.MODEL, seed, dev)

    def train_images(self, seed: int):
        return self.H.images(seed, "train")     # the training seed's own 40k split (cached in the hook copy)

    def test_images(self, seed: int):
        return self.H.images(0, "test")

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        self.H.configure(rules, n_draws)

    def build_twin(self, seed: int, dev: torch.device, scales):
        from cvp.pipeline import convert as V
        net, post = self.load(seed, dev)
        twin = V.convert(net, self.H.plain_variances(post), V.VIT, torch.zeros(1, 3, 32, 32, device=dev))
        return V.place_scales(twin, scales)

    def sites(self, seed: int) -> list[P.Site]:
        return P.vit_sites(self.H.ARCH["depth"], "11n+4")


def build(model: str, arg: str) -> ViTAdapter:
    return ViTAdapter(model, arg)
