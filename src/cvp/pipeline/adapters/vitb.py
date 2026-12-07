"""The fine-tuned ViT-B/16 sets: every weight Bayesian (<set>_vitb16) or the last 2 blocks (<set>_vitb16_last2).

Each set loads a private copy of adapters/vitb_set and calls its functions directly. The
adapter sets mc_batch 256, num_workers 8, fit_n ("all" when the train pool holds at most 10,000 images), m_values
(MC-50 added), lora_patterns and head_attr "classifier". DTD and the last-2 sets use the CVP epoch cap 100, every
other fit 50. Twin and sites: the converter's HF ViT twin (cvp.pipeline.convert_hf) of vitb_set.load's MAP network and
vitb_set.variances, its 10n + 4 layout (placement.vit_sites) with no attention-internal site, so "layer" and
"layer_noattn" compile alike.
"""
from pathlib import Path

import torch

from cvp.pipeline import placement as P
from cvp.pipeline.adapters import load_hook
from cvp.pipeline.adapters.base import ModelAdapter, Resources

POOL_CAP = 10000   # ModelAdapter.fit_n: a train pool at most this large is fitted on whole ("all")
LAST2_METHODS = ("map", "map_T", "map_VS", "cvp", "cvp_k1", "streamlining_k1", "bdk")
RESOURCES = {"dtd": Resources(1, 40, {"capture": 1500, "fit": 1500, "map_t": 120, "map_vs": 180, "score": 900}),
    "resisc45": Resources(1, 40, {"capture": 9000, "fit": 3600, "map_t": 600, "map_vs": 600, "score": 3600}),
    "isic2019": Resources(1, 40, {"capture": 9000, "fit": 3600, "map_t": 600, "map_vs": 600, "score": 3600}),
    "eyepacs": Resources(1, 40, {"capture": 36000, "fit": 3600, "map_t": 600, "map_vs": 900, "score": 14400})}


class ViTBAdapter(ModelAdapter):
    num_workers = 8
    head_attr = "classifier"

    def __init__(self, model: str, name: str):
        self.model, self.name = model, name
        H = self.H = load_hook("vitb_set", "CVP_SVIT", name)
        self.n_classes = H.N_CLASSES
        self.lora_patterns = H.LORA_PATTERNS
        self.mc_batch = H.MC_BATCH
        self.m_values = H.M_VALUES
        n_train = H.TRAIN_POOL.get(H.DATASET, H.SPLIT_SIZES[H.DATASET][0])
        self.fit_n = "all" if n_train <= POOL_CAP else POOL_CAP
        self.epoch_caps = {"cvp": 100} if H.DATASET == "dtd" or H.SCOPE != "full" else {}   # dtd_cap100_step.sh,
        #   the last-2 rows' rr1113c100 refits
        if H.SCOPE != "full":   # Tab. streamlining_vit's last-2 rows (+ MAP + VS, post_deadline_code_fixes); its
            self.methods = LAST2_METHODS   # Streamlining row is the labelled sl_val fit, no student else
        self.resources_ = RESOURCES[H.DATASET]

    def checkpoint(self, seed: int) -> Path:
        return self.H.CKPT_DIR / f"seed{seed}" / "checkpoint.pt"

    def load(self, seed: int, dev: torch.device):
        return self.H.load(self.H.DATASET, self.H.MODEL, seed, dev)

    def train_images(self, seed: int):
        return self.H.images("train")

    def test_images(self, seed: int):
        return self.H.images("test")

    def val_images(self, seed: int):
        """SUQ's validation split (e.g. DTD 1880, RESISC45 6300 images), held out of the fine-tuning."""
        return self.H.images("validation")

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        self.H.configure(rules, n_draws)

    def build_twin(self, seed: int, dev: torch.device, scales):
        from cvp.pipeline import convert as V
        from cvp.pipeline.convert_hf import hf_vit
        net, post = self.load(seed, dev)
        return V.place_scales(hf_vit(net, self.H.variances(net, post)), scales)

    def sites(self, seed: int) -> list[P.Site]:
        return P.vit_sites(12, "10n+4")   # ViT-B/16: 12 layers


def build(model: str, arg: str) -> ViTBAdapter:
    return ViTBAdapter(model, arg)
