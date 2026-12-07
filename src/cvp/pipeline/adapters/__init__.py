"""The adapter registry: ids() lists the model ids of the model table (cvp.model_table), get(model) builds
(once per process) the adapter of one id through its family module's build(model, arg) and sets the adapter's seeds,
cvp_placement, MC draws, teacher file and val_split from the table row.

Families (one module each): cnn (the 12 IVON-paper CNNs), vit (ViT-Ti / ViT-S on CIFAR-100), vitb (the fine-tuned
ViT-B/16 sets), medcnn (the medical ResNet-18), rn50 (ImageNet ResNet-50), and on spec.py's SpecAdapter vit_calib
(the spec CIFAR ViTs), vlm (BEiT-3 / ViLT), laplace (the KFAC Laplace ViT-B/16); llm (the Llama-2 LoRA models,
whose networks load only in their own venvs).

load_hook(module, env, value) loads a private copy of a per-set module of this package (vit_set, vitb_set,
medcnn_set), so two sets of one family live side by side in one process.
"""
import importlib.util
import os
import sys
from pathlib import Path

from cvp.model_table import MODELS
from cvp.pipeline.adapters.base import ModelAdapter

FROM_TABLE = ("seeds", "cvp_placement", "teacher_draws", "ref_draws", "teacher", "val_split")   # what a row sets
_BUILT: dict = {}


def ids() -> list[str]:
    return list(MODELS)


def get(model: str) -> ModelAdapter:
    if model not in MODELS:
        raise KeyError(f"{model}: no adapter (registered: {ids()})")
    if model not in _BUILT:
        row = MODELS[model]
        ad = importlib.import_module(f"cvp.pipeline.adapters.{row.family}").build(model, row.arg)
        for k in FROM_TABLE:
            setattr(ad, k, getattr(row, k))
        _BUILT[model] = ad
    return _BUILT[model]


def load_hook(module: str, env: str, value: str):
    """A private copy of the per-set module adapters/<module>.py, whose module-level set choice reads env `env` at
    import: imported under its own name with env = value for the import only, so two sets of one family (vitti4 and
    vits4, the ViT-B/16 sets) live side by side in one process."""
    name = f"_cvp_hook_{module}_{value}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    old = os.environ.get(env)
    os.environ[env] = value
    try:
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            del os.environ[env]
        else:
            os.environ[env] = old
    sys.modules[name] = mod
    return mod
