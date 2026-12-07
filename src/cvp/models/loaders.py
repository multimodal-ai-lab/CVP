"""Checkpoint readers: a stored checkpoint to (MAP network, posterior variances {parameter name: variance}).

- `ivon_variances`: var = 1 / (ess (hess + wd)) of saved IVON groups, sliced in a given parameter order.
- `subtiny_vit_ivon`, `hf_vit_ivon`: the sub-tiny ViT and the HF ViT-B/16 of an IVON checkpoint ({model, optimizer}).
- `ivon_hf`: an HF network with the means of a state and its IVON variances by the saved groups' names (the VLMs).
- `ivon_cnn`, `resnet50_ivon`, `ivon_var_dict`: the ivon-experiments CNNs and the ImageNet ResNet-50 (an IVON
    optimizer) and their variances by parameter name.
- `hf_vit_laplace`: an HF ViT-B/16 MAP checkpoint and a Laplace diagonal (zero outside the posterior).
- `nlvr2_unilm_to_hf`: a unilm NLVR2 state dict in the HF naming (ivon-experiments' fit_laplace.py).
- `vit_v4_key_to_v5`: a pre-transformers-5 HF ViT parameter name in the transformers-5 naming.

    net, vd = subtiny_vit_ivon("checkpoints/cifar10_vitsubtiny_ivon/seed0/checkpoint.pt")
"""
from pathlib import Path

import torch
from ivon import IVON
from torch import nn

from cvp.models.ivon_checkpoints import ivon_param_groups
from cvp.models.networks import VisionTransformer, resnet50_frn

_VIT_V4_TO_V5 = (   # transformers 5 renamed the HF ViT's encoder, attention and MLP modules
    (".attention.attention.query", ".attention.q_proj"),
    (".attention.attention.key",   ".attention.k_proj"),
    (".attention.attention.value", ".attention.v_proj"),
    (".attention.output.dense",    ".attention.o_proj"),
    (".intermediate.dense",        ".mlp.fc1"),
    (".output.dense",              ".mlp.fc2"),
    (".encoder.layer.",            ".layers."),
)
_NOT_WEIGHTS = ("scale_factor", "temperature_scaling")   # checkpoint keys that are no network parameter


def vit_v4_key_to_v5(name: str) -> str:
    """Rename one pre-v5 HF ViT parameter to its transformers-v5 name."""
    for old, new in _VIT_V4_TO_V5:
        name = name.replace(old, new)
    return name


def ivon_variances(net: nn.Module, groups: list[list[str]], saved: list[dict]) -> dict[str, torch.Tensor]:
    """{name: 1 / (ess (hess + wd))} of every parameter in `groups`, in the network's parameter order: group i's names
    slice saved[i]["hess"] in order (wd: the saved group's weight decay, 0 when absent). Raises when a group's hess is
    not fully consumed."""
    params = dict(net.named_parameters())
    out = {}
    for names, pg in zip(groups, saved, strict=True):
        ess, wd, hess = pg["ess"], pg.get("weight_decay", 0.0), pg["hess"]
        offset = 0
        for name in names:
            p = params[name]
            out[name] = 1.0 / (ess * (hess[offset:offset + p.numel()].reshape(p.shape) + wd))
            offset += p.numel()
        if offset != hess.numel():
            raise RuntimeError(f"an IVON group of {hess.numel()} entries, its parameters hold {offset}")
    return {n: out[n] for n in params if n in out}


def subtiny_vit_ivon(path: str | Path, **arch) -> tuple[nn.Module, dict]:
    """(sub-tiny ViT in eval mode, IVON variances) of an IVON checkpoint: groups decay, then no_wd (LayerNorm
    parameters and biases), in the network's parameter order."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = VisionTransformer(**arch)
    net.load_state_dict(ck["model"])
    groups = [g["param_names"] for g in ivon_param_groups(net, "subtiny_cifar10", 0.0)]
    return net.eval(), ivon_variances(net, groups, ck["optimizer"]["param_groups"])


def hf_vit_ivon(path: str | Path, config) -> tuple[nn.Module, dict]:
    """(HF ViT in eval mode, IVON variances) of an IVON checkpoint with pre-v5 names: groups backbone_decay,
    backbone_nowd, head_decay, head_nowd (no_wd: LayerNorm parameters, biases, the CLS token and the position
    embeddings), each in the checkpoint's key order."""
    from cvp.models.vit_logits import ViTLogits  # here: transformers loads only for the HF ViTs
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = {vit_v4_key_to_v5(k): v for k, v in ck["model"].items()
        if not k.endswith("_var") and not any(s in k for s in _NOT_WEIGHTS)}
    net = ViTLogits(config)
    net.load_state_dict(state)
    no_wd = {f"{mn}.{pn}" for mn, m in net.named_modules() if isinstance(m, nn.LayerNorm)
        for pn, _ in m.named_parameters(recurse=False)}
    no_wd |= {n for n in state if n.endswith(".bias") or "cls_token" in n or "position_embeddings" in n}
    head = {n for n, _ in net.classifier.named_parameters(prefix="classifier")}
    groups = [[n for n in state if (n in no_wd) == nowd and (n in head) == in_head]
        for in_head in (False, True) for nowd in (False, True)]
    return net.eval(), ivon_variances(net, groups, ck["optimizer"]["param_groups"])


def hf_vit_laplace(map_path: str | Path, laplace_path: str | Path, config) -> tuple[nn.Module, dict]:
    """(HF ViT in eval mode, variances) of a MAP checkpoint and a Laplace fit's `posterior_variance`, both with pre-v5
    names; a parameter outside the posterior has variance 0."""
    from cvp.models.vit_logits import ViTLogits
    net = ViTLogits(config)
    net.load_state_dict({vit_v4_key_to_v5(k): v for k, v in
        torch.load(map_path, map_location="cpu", weights_only=False)["model"].items()})
    post = {vit_v4_key_to_v5(k): v for k, v in
        torch.load(laplace_path, map_location="cpu", weights_only=False)["posterior_variance"].items()}
    params = dict(net.named_parameters())
    if post.keys() - params.keys():
        raise KeyError(f"Laplace variances of no parameter: {sorted(post.keys() - params.keys())[:5]}")
    return net.eval(), {n: post[n].to(p.dtype) if n in post else torch.zeros_like(p) for n, p in params.items()}


def ivon_hf(model: nn.Module, state: dict, saved: list[dict]) -> tuple[nn.Module, dict]:
    """(model in eval mode, its IVON variances by parameter name) after loading the means `state` over its weights (a
    "model." prefix dropped, keys of no weight ignored): every saved group's param_names slice its hess in order."""
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=False)
    groups = [[n.removeprefix("model.") for n in pg["param_names"]] for pg in saved]
    return model.eval(), ivon_variances(model, groups, saved)


def nlvr2_unilm_to_hf(state: dict, unilm_json: str = "checkpoints/nlvr2_beit3_ivon/beit3_base_param_names.json",
        hf_json: str = "checkpoints/nlvr2_beit3_ivon/beit3_base_hf_param_names.json") -> dict:
    """A raw unilm NLVR2 state dict in the repo's HF naming (cvp.utils.beit3_checkpoint.unilm_to_hf)."""
    from cvp.utils.beit3_checkpoint import unilm_to_hf
    return unilm_to_hf(state, unilm_json, hf_json)


_IVON_ARGS = {"lr", "ess", "hess_init", "beta1", "beta2", "weight_decay", "mc_samples", "clip_radius"}


def _ivon_checkpoint(ck: dict, model: nn.Module, device) -> tuple[nn.Module, IVON]:
    """(model in eval mode on device with the checkpoint's weights, its IVON optimizer with hess and momentum on
    device) of an ivon-experiments train.py checkpoint."""
    model.load_state_dict(ck["modelstates"])
    model = model.to(device).eval()
    optimizer = IVON(model.parameters(), **{k: v for k, v in ck["optimargs"].items() if k in _IVON_ARGS})
    optimizer.load_state_dict(ck["optimstates"])
    for group in optimizer.param_groups:
        for key in ("hess", "momentum"):
            if isinstance(group.get(key), torch.Tensor):
                group[key] = group[key].to(device)
    return model, optimizer


def ivon_cnn(path: str | Path, device) -> tuple[nn.Module, IVON, str]:
    """(MAP model in eval mode, IVON optimizer holding the posterior, model name) of a train.py checkpoint of an
    ivon-experiments CNN (common.models.STANDARDMODELS)."""
    from common.models import STANDARDMODELS
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["optimname"] != "IVON":
        raise ValueError(f"{path}: optimizer {ck['optimname']}, expected IVON")
    model = STANDARDMODELS[ck["modelname"]](*ck["modelargs"], **ck["modelkwargs"])
    return *_ivon_checkpoint(ck, model, device), ck["modelname"]


def resnet50_ivon(path: str | Path, device) -> tuple[nn.Module, IVON]:
    """(FRN ResNet-50 in eval mode, IVON optimizer) of the IVON paper's ImageNet checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return _ivon_checkpoint(ck, resnet50_frn(num_classes=ck["modelargs"][0]), device)


def ivon_var_dict(model: nn.Module, optimizer: IVON) -> dict[str, torch.Tensor]:
    """{parameter name: 1 / (ess (hess + wd))} of an IVON optimizer over `model`'s parameters (hess clamped at
    1e-30)."""
    ptr_to_name = {p.data_ptr(): name for name, p in model.named_parameters()}
    var_dict = {}
    for group in optimizer.param_groups:
        pvar = 1.0 / (group["ess"] * (group["hess"].clamp(min=1e-30) + group["weight_decay"]))
        offset = 0
        for p in group["params"]:
            n = p.numel()
            name = ptr_to_name.get(p.data_ptr())
            if name is not None:
                var_dict[name] = pvar[offset:offset + n].reshape(p.shape).detach().clone()
            offset += n
    return var_dict
