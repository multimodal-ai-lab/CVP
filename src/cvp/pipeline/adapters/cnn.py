"""The 12 IVON-paper CNNs (ivon-experiments' train.py checkpoints): checkpoint, data and twin of one (dataset, model).

The networks and loaders are ivon-experiments' common package (an editable dependency); the rule sets are
RULES here. The train images are read with the EVAL transform (no augmentation), in dataset order, so
an image's id is its dataset index.

Twin and sites: the converter's twin (cvp.pipeline.convert, policy CNN; `convert_twin`), its sites in log_T order; the
base sites (tag "base") are each FRN + TLU unit's input scale (kind norm_in) and the logit scale. A Placement compiles
through convert.place_scales. The fit state is {position index: log_T} (temperature_state, load_temperatures); the
medical ResNet-18 (adapters/medcnn.py) shares all of it.
"""
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

from cvp.models.cvp.config import ActivationMethod, FinalSoftmaxApproximation, LayerNormMethod, config as cvp_config
from cvp.models.loaders import ivon_cnn, ivon_var_dict
from cvp.pipeline import capture_files as CAP, placement as P
from cvp.pipeline.adapters.base import BUDGET_METHODS, ModelAdapter, Resources
from cvp.pipeline.config import IVON_EXPERIMENTS, REPO

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

DATA_DIR      = IVON_EXPERIMENTS / "datasets"
CKPT_ROOT     = Path(os.environ.get("CVP_CNN_CKPT_ROOT", REPO / "checkpoints" / "ivon_cnn"))   # the shipped
#                                     checkpoints; env CVP_CNN_CKPT_ROOT: another root in the same layout
CKPT          = str(CKPT_ROOT / "{dataset}" / "ivon" / "{model}" / "{seed}" / "checkpoint.pt")
NUM_WORKERS   = 4                     # data loader workers
LORA_PATTERNS = ("conv", "shortcut.0", "linear")   # module-path substrings that get a LoRA adapter: every conv + head

# ══════════════════════════════════════════════════════════════════════════════

RULES = {   # (TLU rule, FRN rule, final softmax); act / norm / out: Streamlining with ONE rule swapped for CVP's
    "cvp": (ActivationMethod.SHIFT, LayerNormMethod.MF, FinalSoftmaxApproximation.SAMPLING),
    "streamlining": (ActivationMethod.DELTA, LayerNormMethod.STREAMLINED, FinalSoftmaxApproximation.PROBIT),
    "act": (ActivationMethod.SHIFT, LayerNormMethod.STREAMLINED, FinalSoftmaxApproximation.PROBIT),
    "norm": (ActivationMethod.DELTA, LayerNormMethod.MF, FinalSoftmaxApproximation.PROBIT),
    "out": (ActivationMethod.DELTA, LayerNormMethod.STREAMLINED, FinalSoftmaxApproximation.SAMPLING),
    # noact / nonorm / noout: CVP with ONE rule swapped back to Streamlining's
    "noact": (ActivationMethod.DELTA, LayerNormMethod.MF, FinalSoftmaxApproximation.SAMPLING),
    "nonorm": (ActivationMethod.SHIFT, LayerNormMethod.STREAMLINED, FinalSoftmaxApproximation.SAMPLING),
    "noout": (ActivationMethod.SHIFT, LayerNormMethod.MF, FinalSoftmaxApproximation.PROBIT),
}

# estimated seconds per unit on one A100
SECONDS = {"cifar10": 1.0, "cifar100": 1.0, "tinyimagenet": 2.0}   # x the per-unit base below
BASE = {"capture": 2400, "fit": 900, "map_t": 120, "map_vs": 180, "score": 1500}


def load(dataset: str, model: str, seed: int, device: torch.device):
    """(MAP model, IVON optimizer) of one train.py checkpoint; the checkpoint must be the model asked for."""
    from common.dataloaders import OUTCLASS  # here: the loaders' torchvision / datasets imports cost seconds
    path = CKPT.format(dataset=dataset, model=model, seed=seed)
    net, opt, name = ivon_cnn(path, device)
    if name != model:
        raise RuntimeError(f"{path} holds {name}, not {model}")
    head = net.linear1 if hasattr(net, "linear1") else net.linear
    if head.out_features != OUTCLASS[dataset]:
        raise RuntimeError(f"{path}: {head.out_features} classes, {dataset} has {OUTCLASS[dataset]}")
    return net, opt


def head_attr(model: str) -> str:
    """The classifier's attribute on the MAP network (the L-EDD variance head wraps it)."""
    return "linear1" if model in ("resnet20", "preresnet110") else "linear"


def train_eval_dataset(dataset: str) -> Dataset:
    """Every train image through ivon-experiments' eval transform (ToTensor + Normalize, no augmentation).

    Their train-loader factory builds this dataset as the validation side of a split; any split gives the same
    underlying dataset object, which covers all NTRAIN images in order."""
    from common.dataloaders import NTRAIN, TRAINDATALOADERS
    ds = TRAINDATALOADERS[dataset](str(DATA_DIR), 0.5, 0, False, 1, 1)[1].dataset.dataset
    if len(ds) != NTRAIN[dataset]:
        raise RuntimeError(f"{dataset}: {len(ds)} train images, expected {NTRAIN[dataset]}")
    return ds


def test_dataset(dataset: str) -> Dataset:
    from common.dataloaders import NTEST, TESTDATALOADER
    ds = TESTDATALOADER[dataset](str(DATA_DIR), 0, False, 1).dataset
    if len(ds) != NTEST[dataset]:
        raise RuntimeError(f"{dataset}: {len(ds)} test images, expected {NTEST[dataset]}")
    return ds


def configure(rule: str, n_draws: int = 1000) -> None:
    """The propagation rules and final softmax of `rule` on the global cvp_config (read per forward call)."""
    cvp_config.tlu_method, cvp_config.layernorm_method, cvp_config.final_softmax_method = RULES[rule]
    cvp_config.final_softmax_samples = n_draws


def load_temperatures(twin, state: dict) -> None:
    """Write fitted temperatures ({position index: log_T}) into a twin whose temperature shapes match."""
    pos = twin.positions()
    with torch.no_grad():
        for i, v in state.items():
            if pos[i].log_T.shape != v.shape:
                raise RuntimeError(f"position {i}: fitted log_T {tuple(v.shape)}, twin {tuple(pos[i].log_T.shape)}")
            pos[i].log_T.copy_(v)


def temperature_state(twin) -> dict:
    return {i: m.log_T.detach().cpu().clone() for i, m in enumerate(twin.positions())}


def convert_twin(net, opt, size: int, dev: torch.device):
    """The converter's twin of an IVON CNN (policy CNN) with every scale at T = 1, before place_scales."""
    from cvp.pipeline import convert as V
    return V.convert(net, ivon_var_dict(net, opt), V.CNN, torch.zeros(1, 3, size, size, device=dev))


class CNNAdapter(ModelAdapter):
    def __init__(self, model: str, dataset: str, arch: str):
        from common.dataloaders import OUTCLASS
        self.model, self.dataset, self.arch = model, dataset, arch
        self.n_classes = OUTCLASS[dataset]
        self.head_attr = head_attr(arch)
        self.lora_patterns = LORA_PATTERNS
        self.mc_batch = CAP.BATCH[dataset]
        self.num_workers = NUM_WORKERS
        self.bench_flops = f"{dataset}_{arch}"   # the bench FLOP cells' model name
        self.map_sets = tuple(RULES)
        self.scale_acts = P.ACTS
        self.budget_methods = BUDGET_METHODS
        self.resources_ = Resources(1, 40, {k: v * SECONDS[dataset] for k, v in BASE.items()})
        self._data: dict = {}

    def checkpoint(self, seed: int) -> Path:
        return Path(CKPT.format(dataset=self.dataset, model=self.arch, seed=seed))

    def load(self, seed: int, dev: torch.device):
        return load(self.dataset, self.arch, seed, dev)

    def train_images(self, seed: int):
        if "train" not in self._data:
            self._data["train"] = train_eval_dataset(self.dataset)
        return self._data["train"]

    def test_images(self, seed: int):
        if "test" not in self._data:
            self._data["test"] = test_dataset(self.dataset)
        return self._data["test"]

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        configure(rules, n_draws)

    def build_twin(self, seed: int, dev: torch.device, scales):
        from common.dataloaders import INSIZE

        from cvp.pipeline.convert import place_scales
        return place_scales(convert_twin(*load(self.dataset, self.arch, seed, dev), INSIZE[self.dataset], dev), scales)

    def sites(self, seed: int) -> list[P.Site]:
        from common.dataloaders import INSIZE
        cpu = torch.device("cpu")
        return convert_twin(*load(self.dataset, self.arch, seed, cpu), INSIZE[self.dataset], cpu).sites()

    def temperature_state(self, twin) -> dict:
        return temperature_state(twin)

    def load_temperatures(self, twin, state: dict) -> None:
        load_temperatures(twin, state)


def build(model: str, arg) -> CNNAdapter:
    return CNNAdapter(model, *arg)
