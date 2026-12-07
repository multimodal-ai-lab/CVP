"""BEiT-3 on NLVR2 of the spec family: its IVON checkpoint (load_base_state: the HF network and its variances;
the twin is convert_hf.hf_vlm's) and the students' mean model (make_mean_model). The module globals below are the
model's configuration; the pipeline adapter sets them on this module."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Beit3Config
from transformers.models.beit3.modeling_beit3 import Beit3ForImagesAndTextClassification

from cvp.models.loaders import ivon_hf
from cvp.models.twins.common import DEVICE
from cvp.utils.beit3_checkpoint import load_beit3_ivon_checkpoint
from cvp.utils.hf_helper import load_model_with_overrides
from cvp.utils.optimizer_helper import json_param_names, set_param_names

STATE = (   # the run globals that consumers set on this module
    "CHECKPOINT_ROOT", "CKPT_TEMPLATE", "CONFIG_OVERRIDES", "DEVICE", "HF_MODEL_ID", "PARAM_NAMES_PATH",
    "UNILM_PARAM_NAMES_PATH",
)

CHECKPOINT_ROOT         = Path("checkpoints/nlvr2_b3b/"
    "ivon_100_1e-5_0.9999_5e-4_ess1e8_8samples_clip1e-3_25")
# Relative to CHECKPOINT_ROOT. Either half-name of a published `_model`/`_optimizer`
# pair, or a combined beit3 `checkpoint-<tag>.pth` — load_beit3_ivon_checkpoint reads
# both layouts.
CKPT_TEMPLATE           = "beit3_base_seed_{s}_best_cov1to5_mu_model.pth"
HF_MODEL_ID             = "Raghavan/beit3_base_patch16_224_nlvr2"
PARAM_NAMES_PATH        = "checkpoints/nlvr2_beit3_ivon/beit3_base_hf_param_names.json"
UNILM_PARAM_NAMES_PATH  = "checkpoints/nlvr2_beit3_ivon/beit3_base_param_names.json"
                                        # only read when a checkpoint is in unilm naming
# The dropout-free eval config every method builds its BEiT-3 with.
CONFIG_OVERRIDES = {
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
    "encoder_normalize_before": True,
}


def load_base_state(seed: int):
    """(HF Beit3ForImagesAndTextClassification in eval mode, its IVON variances) from the IVON model + optimizer pair,
    or None."""
    ckpt_path = CHECKPOINT_ROOT / CKPT_TEMPLATE.format(s=seed)
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path} — skipping")
        return None
    model, _ = load_model_with_overrides(Beit3ForImagesAndTextClassification, Beit3Config, HF_MODEL_ID,
        HF_MODEL_ID, config_overrides=CONFIG_OVERRIDES)
    state_dict, opt_state = load_beit3_ivon_checkpoint(ckpt_path, PARAM_NAMES_PATH, UNILM_PARAM_NAMES_PATH)
    set_param_names(opt_state, json_param_names(PARAM_NAMES_PATH))
    return ivon_hf(model, state_dict, opt_state["param_groups"])


class Beit3NLVR2MeanWithT(Beit3ForImagesAndTextClassification):
    """Beit3ForImagesAndTextClassification with a learnable temperature scalar for mean-only calibration."""

    def __init__(self, config):
        super().__init__(config)
        self.log_T = nn.Parameter(torch.zeros(1))
        for name, p in self.named_parameters():
            if name != "log_T":
                p.requires_grad_(False)

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp()

    def forward_logits(self, bd: dict) -> torch.Tensor:
        return super().forward(
            input_ids=bd["input_ids"],
            attention_mask=bd["attention_mask"],
            pixel_values=bd["pixel_values"],
        ).logits

    def forward(self, bd: dict) -> torch.Tensor:
        return F.softmax(self.forward_logits(bd) / self.T, dim=-1)


def make_mean_model(seed: int):
    """The stock-model methods always read the IVON mean network."""
    bundle = load_base_state(seed)
    if bundle is None:
        return None
    net = bundle[0]
    model = Beit3NLVR2MeanWithT(net.config).to(DEVICE)
    model.load_state_dict(net.state_dict(), strict=False)
    return model
