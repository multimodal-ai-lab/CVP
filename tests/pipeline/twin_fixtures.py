"""The stored twin fixtures of tests/fixtures/twins/ and the random-init networks they were recorded on.

One file per family kind (KINDS) holds the outputs of the hand-written twin of that kind: the site list, the rule of
every rule-layer call and the logit mean and variance with a random scale at every site under every rule set of the
kind's adapter, a per-channel placement, the legacy placement masks and, on seed-0 checkpoints, the stored fits. A VLM
kind's file (VLM) holds the site list, the rule calls, the logit pair at all_sites and at base with random scales under
both rule sets, the MAP logits, one FlatSampler draw, the variance order and the legacy masks of four placements. The
tests rebuild the network with `build(kind)` and compare the converted twin with the file (`match`): bit for bit on
one thread of the recording CPU type, else within RTOL (another CPU's kernels may round the last bits differently).

    net, vd, x = build("resnet20"); fx = load("resnet20")
"""
from pathlib import Path

import torch

from cvp.evaluation import names
from cvp.pipeline import adapters

DIR = Path(__file__).resolve().parents[1] / "fixtures" / "twins"
CNN_ARCHS = ("resnet20", "preresnet110", "resnet18wide", "densenet121")
KINDS = {   # family kind -> the adapter whose rule sets the fixture holds
    **{a: f"cifar10_{a}_ivon" for a in CNN_ARCHS}, "resnet18_224": "isic2019_resnet18_ivon",
    "resnet50": "imagenet_resnet50_ivon", "vitsubtiny": "cifar10_vitsubtiny_ivon", "vitti4": "cifar100_vitti4_ivon",
    "vits4": "cifar100_vits4_ivon", "vitb": "dtd_vitb16_ivon", "vitb16": "cifar100_vitb16_ivon"}
RECORDED_CPU = "AMD EPYC 7313 16-Core Processor"   # the CPU type the fixtures were recorded on
RTOL = 1e-5                                         # match on another CPU type
HF_CONFIG = {"hidden_size": 16, "num_hidden_layers": 12, "num_attention_heads": 2, "intermediate_size": 32,
    "image_size": 16, "patch_size": 8, "num_labels": 5}   # the random-init ViT-B kinds' tiny HF config
VLM = {"viltvqa": "vqav2_vilt_ivon", "beitvqa": "vqav2_beit3_ivon", "beitnlvr2": "nlvr2_beit3_ivon"}   # VLM kinds
_TINY = {"hidden_size": 16, "num_hidden_layers": 3, "num_attention_heads": 2, "intermediate_size": 32,
    "image_size": 16, "patch_size": 8, "vocab_size": 50}
VLM_CONFIG = {   # the random-init VLM kinds' tiny HF configs (the real models' layer flags)
    "viltvqa": _TINY | {"max_position_embeddings": 16, "num_labels": 5, "max_image_length": -1},
    **{k: _TINY | {"max_position_embeddings": 64, "num_labels": c, "sub_layernorm": True,
        "encoder_normalize_before": k == "beitnlvr2", "dropout": 0.0, "attention_dropout": 0.0,
        "activation_dropout": 0.0} for k, c in (("beitvqa", 5), ("beitnlvr2", 2))},
}


def _ivon(net):
    """(IVON optimizer, variances): random Hessians in [0.25, 0.75], ess 5e4 (finite Streamlining variances)."""
    from ivon import IVON

    from cvp.models.loaders import ivon_var_dict as _build_var_dict
    opt = IVON(net.parameters(), lr=0.2, ess=5e4, hess_init=0.5, weight_decay=2e-4)
    g = torch.Generator().manual_seed(1)
    for group in opt.param_groups:
        group["hess"].copy_(torch.rand(group["hess"].shape, generator=g) * 0.5 + 0.25)
    return opt, _build_var_dict(net, opt)


def _uniform(net) -> dict:
    g = torch.Generator().manual_seed(1)
    return {k: torch.rand(v.shape, generator=g) * 1e-3 for k, v in net.named_parameters()}


def _vlm(kind: str):
    """(HF network in eval mode, variances, input batch) of a random-init VLM kind; the second item pads its text and,
    on ViLT, masks half of its image."""
    from transformers import Beit3Config, ViltConfig, ViltForQuestionAnswering
    from transformers.models.beit3.modeling_beit3 import (
        Beit3ForImagesAndTextClassification,
        Beit3ForQuestionAnswering,
    )
    if kind == "viltvqa":
        net = ViltForQuestionAnswering(ViltConfig(**VLM_CONFIG[kind]))
    else:
        cls = Beit3ForQuestionAnswering if kind == "beitvqa" else Beit3ForImagesAndTextClassification
        net = cls(Beit3Config(**VLM_CONFIG[kind]))
    g = torch.Generator().manual_seed(2)
    mask = torch.ones(2, 6, dtype=torch.long)
    mask[1, 4:] = 0
    x = {"input_ids": torch.randint(1, 50, (2, 6), generator=g), "attention_mask": mask}
    if kind == "viltvqa":
        pix = torch.ones(2, 32, 32, dtype=torch.long)
        pix[1, :, 16:] = 0
        x |= {"token_type_ids": torch.zeros(2, 6, dtype=torch.long), "pixel_values": torch.randn(2, 3, 32, 32,
            generator=g), "pixel_mask": pix}
    else:
        x["pixel_values"] = torch.randn(2, *((2,) if kind == "beitnlvr2" else ()), 3, 16, 16, generator=g)
    net = net.eval()
    return net, _uniform(net), x


def build(kind: str):
    """(MAP network in eval mode, its posterior variances, input) of a kind's random-init network; the CNN kinds add
    their IVON optimizer as a fourth element, the VLM kinds' input is a batch dict."""
    torch.manual_seed(0)
    if kind in VLM:
        return _vlm(kind)
    if kind in CNN_ARCHS or kind in ("resnet18_224", "resnet50"):
        if kind == "resnet18_224":
            from cvp.models.ivon_checkpoints import resnet18_224
            net, size = resnet18_224(8), 64
        elif kind == "resnet50":
            from cvp.models.networks import resnet50_frn
            net, size = resnet50_frn(10), 64
        else:
            from common.models import STANDARDMODELS
            net, size = STANDARDMODELS[kind](10, 32), 32
        net = net.eval()
        opt, vd = _ivon(net)
        return net, vd, torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(2)), opt
    if kind in ("vitb", "vitb16"):
        from transformers import ViTConfig, ViTForImageClassification
        net = ViTForImageClassification(ViTConfig(**HF_CONFIG)).eval()
        return net, _uniform(net), torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    from cvp.models.networks import VisionTransformer
    net = VisionTransformer(**({} if kind == "vitsubtiny" else adapters.get(KINDS[kind]).H.ARCH)).eval()
    return net, _uniform(net), torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(2))


def convert(kind: str, net, vd, x):
    """The converted twin of a kind's network, every scale at T = 1."""
    from cvp.pipeline import convert as V
    if kind in VLM:
        from cvp.pipeline.convert_hf import hf_vlm
        return hf_vlm(net, vd)
    if kind in ("vitb", "vitb16"):
        from cvp.pipeline.convert_hf import hf_vit
        return hf_vit(net, vd)
    policy = V.RN50 if kind == "resnet50" else V.VIT if kind.startswith("vit") else V.CNN
    return V.convert(net, vd, policy, x[:1])


def load(kind: str) -> dict:
    """The fixture of `kind`; the model ids of its "stored" fits read as their new ids."""
    fx = torch.load(DIR / f"{kind}.pt", weights_only=False)
    if "stored" in fx:
        fx["stored"] = {names.model(m): rec for m, rec in fx["stored"].items()}
    return fx


def bits(a, b) -> bool:
    """Mean and variance of two ParamPairs (or (mean, var) tuples) equal bit for bit."""
    a, b = [(p.mean, p.var) if hasattr(p, "mean") else p for p in (a, b)]
    return all(p.dtype == q.dtype and p.shape == q.shape and torch.equal(p.contiguous().view(torch.uint8),
        q.contiguous().view(torch.uint8)) for p, q in zip(a, b))


def cpu_model() -> str:
    """The CPU's model name (/proc/cpuinfo); "" where the file has none."""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""


def match(a, b) -> bool:
    """bits on the recording CPU type, else every value within RTOL of the fixture's (relative, NaN equals NaN)."""
    if cpu_model() == RECORDED_CPU:
        return bits(a, b)
    a, b = [(p.mean, p.var) if hasattr(p, "mean") else p for p in (a, b)]
    return all(p.shape == q.shape and torch.allclose(p, q, rtol=RTOL, atol=0.0, equal_nan=True) for p, q in zip(a, b))
