"""ViLT on VQAv2 of the spec family: its IVON checkpoint (load_base_state: the HF network and its variances; the
twin is convert_hf.hf_vlm's), the sigmoid readout (final_sigmoid) and the students' mean model (make_mean_model).
The module globals below are the model's configuration; the pipeline adapter sets them on this module."""
from pathlib import Path

import torch
from torch import nn
from transformers import ViltConfig, ViltForQuestionAnswering

from cvp.models.cvp.readout import sigmoid_moments
from cvp.models.loaders import ivon_hf
from cvp.models.twins.common import DEVICE
from cvp.utils.hf_helper import load_model_with_overrides
from cvp.utils.optimizer_helper import flatten_ivon2_hessians, set_param_names, vilt_param_names

STATE = (   # the run globals and hooks that consumers set on this module
    "CKPT_SUBDIR", "DEVICE", "FINAL_SIGMOID", "MODEL_ROOT", "N_FINAL_SIGMOID_SAMPLES", "OPTIMIZER_ROOT",
    "SIGMOID_CORR", "final_sigmoid", "sigmoid_moments",
)

MODEL_ROOT              = Path("checkpoints/vqav2_vilt_ivon")
OPTIMIZER_ROOT          = MODEL_ROOT   # the IVON posterior sits beside the means
CKPT_SUBDIR             = "epoch12"     # the trainval retrain's last epoch
# VQA scores each answer independently, so the head is a sigmoid rather than a
# softmax; SIGMOID_CORR keeps the correction term in its variance propagation.
SIGMOID_CORR            = True
FINAL_SIGMOID           = "probit"      # probit = sigmoid_moments's closed form (the paper) | sampling = the mean of the
                                        # exact sigmoid over N_FINAL_SIGMOID_SAMPLES reparametrised Gaussian draws
N_FINAL_SIGMOID_SAMPLES = 1000          # draws when FINAL_SIGMOID = "sampling" (chunks of 100)


def final_sigmoid(pair) -> torch.Tensor:
    """The predictive from the Gaussian logits: SIGMOID_CORR off -> the mean's sigmoid; FINAL_SIGMOID probit ->
    sigmoid_moments's closed form; sampling -> the mean of the exact sigmoid over reparametrised draws."""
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
    """(HF ViltForQuestionAnswering in eval mode, its IVON variances) for this seed, or None to skip it."""
    model_dir = MODEL_ROOT / f"seed{seed}" / CKPT_SUBDIR / "model"
    opt_path  = OPTIMIZER_ROOT / f"seed{seed}" / CKPT_SUBDIR / "optimizer.pth"
    if not model_dir.exists():
        print(f"  Model dir not found: {model_dir} — skipping")
        return None
    if not opt_path.exists():
        print(f"  Optimizer not found: {opt_path} — skipping")
        return None
    model, _ = load_model_with_overrides(ViltForQuestionAnswering, ViltConfig, str(model_dir), str(model_dir))
    opt_state = torch.load(opt_path, map_location="cpu", weights_only=False)
    flatten_ivon2_hessians(opt_state)      # a no-op on an ivon state
    set_param_names(opt_state, vilt_param_names(model))
    return ivon_hf(model, model.state_dict(), opt_state["param_groups"])


class ViltMeanWithT(ViltForQuestionAnswering):
    """ViltForQuestionAnswering with a learnable temperature scalar for mean-only calibration."""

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
            token_type_ids=bd["token_type_ids"],
            pixel_values=bd["pixel_values"],
            pixel_mask=bd["pixel_mask"],
        ).logits

    def forward(self, bd: dict) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(bd) / self.T)


def make_mean_model(seed: int):
    model_dir = MODEL_ROOT / f"seed{seed}" / CKPT_SUBDIR / "model"
    if not model_dir.exists():
        print(f"  Model dir not found: {model_dir} — skipping")
        return None
    model = ViltMeanWithT.from_pretrained(str(model_dir)).to(DEVICE)
    # from_pretrained materialises only the checkpoint's keys; log_T is not one of them and transformers 5
    # leaves it UNINITIALISED (T = 0, NLL 14 on the h30000 seed-1 LoRA method) — set it.
    model.log_T.data.zero_()
    return model
