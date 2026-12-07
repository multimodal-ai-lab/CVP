"""IVON optimizer states of the VLM checkpoints: the ivon2 layout and the parameter names that old checkpoints lack.

    flatten_ivon2_hessians(opt); set_param_names(opt, vilt_param_names(model))
"""
import json
from pathlib import Path

import torch
from torch import nn


def flatten_ivon2_hessians(optimizer_state_dict: dict) -> None:
    """Give a ivon2 optimizer state the ivon layout: one flat ``hess`` per param group.

    ivon2 stores a ``hessian`` per parameter under ``state[idx]`` and lists the indices in each group's ``params``;
    concatenated in ``params`` order they are the group's flat ``hess``. Mutates in place; a no-op when every group
    already carries ``hess``.
    """
    groups = optimizer_state_dict["param_groups"]
    if all("hess" in pg for pg in groups):
        return
    state = optimizer_state_dict["state"]
    for pg in groups:
        pg["hess"] = torch.cat([state[i]["hessian"].reshape(-1) for i in pg["params"]])


def vilt_param_names(model: nn.Module) -> list[list[str]]:
    """The four IVON groups of a ViLT VQA model: vilt norm / bias, classifier norm / bias, vilt rest, classifier
    rest (scales and *_var parameters excluded)."""
    def filtered(predicate):
        return [n for n, _ in model.named_parameters() if "_var" not in n and "scal" not in n and predicate(n)]

    def norm_or_bias(n):
        return "norm" in n or "bias" in n

    return [filtered(lambda n: "vilt" in n and norm_or_bias(n)),
        filtered(lambda n: "classifier" in n and norm_or_bias(n)),
        filtered(lambda n: "vilt" in n and not norm_or_bias(n)),
        filtered(lambda n: "classifier" in n and not norm_or_bias(n))]


def json_param_names(path: str | Path) -> list[list[str]]:
    """The IVON groups of a BEiT-3 model: the values of its parameter-name json, in order."""
    return list(json.loads(Path(path).read_text()).values())


def set_param_names(optimizer_state_dict: dict, names_per_group: list[list[str]]) -> None:
    """Add param_names to the optimizer groups that lack them (old checkpoints); mutates in place. Raises when the
    group count or a group's size differs."""
    groups = optimizer_state_dict["param_groups"]
    if all("param_names" in pg for pg in groups):
        return
    if len(names_per_group) != len(groups):
        raise ValueError(f"{len(names_per_group)} name groups for {len(groups)} optimizer groups")
    for i, (pg, names) in enumerate(zip(groups, names_per_group)):
        if "param_names" not in pg:
            if len(pg["params"]) != len(names):
                raise ValueError(f"group {i}: {len(pg['params'])} parameters, {len(names)} names")
            pg["param_names"] = names
