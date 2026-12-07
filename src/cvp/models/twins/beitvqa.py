"""BEiT-3 on VQAv2 of the spec family: its IVON checkpoint (load_base_state: the HF network and its variances;
the twin is convert_hf.hf_vlm's), the sigmoid readout (final_sigmoid) and the students' mean model
(make_mean_model). The module globals below are the model's configuration; the pipeline adapter sets them on this
module."""
from pathlib import Path

import torch
from torch import nn
from transformers import Beit3Config
from transformers.models.beit3.modeling_beit3 import Beit3ForQuestionAnswering

from cvp.models.cvp.readout import sigmoid_moments
from cvp.models.loaders import ivon_hf
from cvp.models.twins.common import DEVICE
from cvp.utils.beit3_checkpoint import load_beit3_ivon_checkpoint
from cvp.utils.hf_helper import load_model_with_overrides
from cvp.utils.optimizer_helper import json_param_names, set_param_names

STATE = (   # the run globals and hooks that consumers set on this module
    "CHECKPOINT_ROOT", "CKPT_TEMPLATE", "CONFIG_OVERRIDES", "DEVICE", "FINAL_SIGMOID", "HF_MODEL_ID",
    "N_FINAL_SIGMOID_SAMPLES", "PARAM_NAMES_PATH", "SIGMOID_CORR", "UNILM_PARAM_NAMES_PATH", "final_sigmoid",
    "sigmoid_moments",
)

CHECKPOINT_ROOT         = Path("checkpoints/vqav2_beit3_ivon")
HF_MODEL_ID             = "Raghavan/beit3_base_patch16_480_vqa"
PARAM_NAMES_PATH        = "checkpoints/vqav2_beit3_ivon/beit3_base_hf_param_names.json"
UNILM_PARAM_NAMES_PATH  = "checkpoints/vqav2_beit3_ivon/beit3_base_param_names.json"
                                        # only read when a checkpoint is in unilm naming
# Relative to CHECKPOINT_ROOT. Either half-name of a published `_model`/`_optimizer`
# pair, or a combined beit3 `checkpoint-<tag>.pth` — load_beit3_ivon_checkpoint reads
# both layouts.
CKPT_TEMPLATE           = "seed{s}/best_cov1to5_mu_model.pth"
# VQA scores each answer independently, so the head is a sigmoid rather than a
# softmax; SIGMOID_CORR keeps the correction term in its variance propagation.
SIGMOID_CORR            = True
FINAL_SIGMOID           = "probit"      # --final_sigmoid: probit = sigmoid_moments's closed form | sampling = the mean of the
                                        # exact sigmoid over N_FINAL_SIGMOID_SAMPLES reparametrised Gaussian draws
                                        # (the viltvqa twin's option, same code); in fit AND eval
N_FINAL_SIGMOID_SAMPLES = 1000          # draws when FINAL_SIGMOID = "sampling" (chunks of 100)
# The dropout-free eval config every method builds its BEiT-3 with. Unlike NLVR2 this
# model does NOT normalize before the encoder blocks.
CONFIG_OVERRIDES = {
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
    "encoder_normalize_before": False,
}


def final_sigmoid(pair) -> torch.Tensor:
    """The predictive from the Gaussian logits (viltvqa.final_sigmoid): SIGMOID_CORR off -> the mean's
    sigmoid; FINAL_SIGMOID probit -> sigmoid_moments's closed form; sampling -> the mean of the exact sigmoid over
    reparametrised draws."""
    if not SIGMOID_CORR:
        return torch.sigmoid(pair.mean)
    if FINAL_SIGMOID == "probit":
        return sigmoid_moments(pair).mean
    std = pair.var.clamp_min(0).sqrt()
    out = torch.zeros_like(pair.mean)
    for start in range(0, N_FINAL_SIGMOID_SAMPLES, 100):
        k = min(100, N_FINAL_SIGMOID_SAMPLES - start)
        eps = torch.randn((k,) + pair.mean.shape, device=pair.mean.device, dtype=pair.mean.dtype)
        out = out + torch.sigmoid(pair.mean + std * eps).sum(0)
    return out / N_FINAL_SIGMOID_SAMPLES


def load_base_state(seed: int):
    """(HF Beit3ForQuestionAnswering in eval mode, its IVON variances) from the IVON model + optimizer pair, or None."""
    ckpt_path = CHECKPOINT_ROOT / CKPT_TEMPLATE.format(s=seed)
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path} — skipping")
        return None
    model, _ = load_model_with_overrides(Beit3ForQuestionAnswering, Beit3Config, HF_MODEL_ID, HF_MODEL_ID,
        config_overrides=CONFIG_OVERRIDES)
    state_dict, opt_state = load_beit3_ivon_checkpoint(ckpt_path, PARAM_NAMES_PATH, UNILM_PARAM_NAMES_PATH)
    set_param_names(opt_state, json_param_names(PARAM_NAMES_PATH))
    return ivon_hf(model, state_dict, opt_state["param_groups"])


class Beit3VQAMeanWithT(Beit3ForQuestionAnswering):
    """Beit3ForQuestionAnswering with a learnable temperature scalar for mean-only calibration."""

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
        return torch.sigmoid(self.forward_logits(bd) / self.T)


def make_mean_model(seed: int):
    bundle = load_base_state(seed)
    if bundle is None:
        return None
    net = bundle[0]
    model = Beit3VQAMeanWithT(net.config).to(DEVICE)
    model.load_state_dict(net.state_dict(), strict=False)
    return model
