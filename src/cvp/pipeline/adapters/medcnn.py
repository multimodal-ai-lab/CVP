"""The medical ResNet-18 (posteriors/train_map.py IVON checkpoints, FRN + TLU from scratch at 224 px): a private copy of
adapters/medcnn_set per set (its CVP_MEDCNN choice is read at import); its functions are called directly. Its twin is
the converter's CNN twin (adapters/cnn.py convert_twin), so the scales move through adapters/cnn.py's
temperature_state / load_temperatures.

The adapter sets mc_batch 256, num_workers 8, fit_n "all" (the 10,000-image TRAIN_POOL), m_values (MC-50 added),
lora_patterns and head_attr "fc". Contained global state: configure writes cvp_config.
"""
from pathlib import Path

import torch

from cvp.pipeline import placement as P
from cvp.pipeline.adapters import load_hook
from cvp.pipeline.adapters.base import ModelAdapter, Resources
from cvp.pipeline.adapters.cnn import convert_twin, load_temperatures, temperature_state


class MedCNNAdapter(ModelAdapter):
    num_workers = 8
    head_attr = "fc"
    fit_n = "all"

    def __init__(self, model: str, name: str):
        self.model, self.name = model, name
        H = self.H = load_hook("medcnn_set", "CVP_MEDCNN", name)
        if H.VC.TRAIN_POOL[H.DATASET] > ModelAdapter.fit_n:
            raise RuntimeError(f"{name}: a train pool of {H.VC.TRAIN_POOL[H.DATASET]} is larger than the fit budget "
                f"{ModelAdapter.fit_n}")
        self.n_classes = H.N_CLASSES
        self.lora_patterns = H.LORA_PATTERNS
        self.mc_batch = H.MC_BATCH
        self.m_values = H.VC.M_VALUES
        self.resources_ = Resources(1, 40, {"capture": 7200, "fit": 1800, "map_t": 300, "map_vs": 300, "score": 2400})

    def checkpoint(self, seed: int) -> Path:
        return self.H.CKPT_DIR / f"seed{seed}" / "checkpoint.pt"

    def load(self, seed: int, dev: torch.device):
        return self.H.load(self.H.DATASET, self.H.MODEL, seed, dev)

    def train_images(self, seed: int):
        return self.H.images("train")

    def test_images(self, seed: int):
        return self.H.images("test")

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        self.H.configure(rules, n_draws)

    def build_twin(self, seed: int, dev: torch.device, scales):
        from cvp.pipeline.convert import place_scales
        return place_scales(convert_twin(*self.H.load(self.H.DATASET, self.H.MODEL, seed, dev), 224, dev), scales)

    def sites(self, seed: int) -> list[P.Site]:
        cpu = torch.device("cpu")
        return convert_twin(*self.H.load(self.H.DATASET, self.H.MODEL, seed, cpu), 224, cpu).sites()

    def temperature_state(self, twin) -> dict:
        return temperature_state(twin)

    def load_temperatures(self, twin, state: dict) -> None:
        load_temperatures(twin, state)


def build(model: str, arg: str) -> MedCNNAdapter:
    return MedCNNAdapter(model, arg)
