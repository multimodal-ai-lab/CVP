"""Read a BEiT-3 IVON checkpoint in any of the layouts that training runs write.

`load_beit3_ivon_checkpoint` normalises four axes at load time:

- file layout: a `<stem>_model.pth` + `<stem>_optimizer.pth` pair, or one `checkpoint-<tag>.pth`;
- module prefix: a DDP-wrapped run prefixes every key with "module.";
- parameter names: unilm names (beit3.text_embed) or HF names (beit3.text_embedding), see `unilm_to_hf`;
- hessian: a flat per-group `hess` (IVON) or a per-parameter `hessian` (ivon2), see `_flatten_hessian`.

Usage: `state, opt = load_beit3_ivon_checkpoint(path, hf_json, unilm_json)`.
"""

import json
from pathlib import Path

import torch

__all__ = ["load_beit3_ivon_checkpoint", "unilm_to_hf"]


def _hf_names(hf_json: str | Path) -> list[list[str]]:
    """The per-group HF parameter names, in the order the optimizer groups them."""
    return list(json.loads(Path(hf_json).read_text()).values())


def unilm_to_hf(state: dict, unilm_json: str | Path, hf_json: str | Path) -> dict:
    """Rename a raw unilm BEiT-3 state dict to the repo's HF naming.

    The two ordered per-group param-name jsons are parallel; zipping them yields the
    exact rename the converted IVON checkpoints already carry. Raises on unmapped
    keys — a silently partial rename loads cleanly and predicts at chance, which is
    how it was found.
    """
    unilm = json.loads(Path(unilm_json).read_text())
    hf = json.loads(Path(hf_json).read_text())
    rename = {a.removeprefix("module."): b.removeprefix("model.")
        for group in unilm for a, b in zip(unilm[group], hf[group])}
    state = {k.removeprefix("module."): v for k, v in state.items()}
    unmapped = [k for k in state if k not in rename]
    if unmapped:
        raise SystemExit(f"unmapped unilm keys (rename jsons incomplete): {unmapped[:6]}")
    return {rename[k]: v for k, v in state.items()}


def _normalise_state(state: dict, names_per_group, unilm_json, hf_json) -> dict:
    """Strip any DDP prefix and put the keys in HF naming."""
    stripped = {k.removeprefix("module."): v for k, v in state.items()}
    wanted = {n.removeprefix("model.") for group in names_per_group for n in group}
    if set(stripped) == wanted:
        return stripped
    if unilm_json is None:
        missing = sorted(wanted - set(stripped))[:5]
        raise SystemExit(
            f"checkpoint is not in HF naming and no unilm_json was given; "
            f"first unmatched HF names: {missing}")
    renamed = unilm_to_hf(state, unilm_json, hf_json)
    if set(renamed) != wanted:
        raise SystemExit(
            f"rename left {len(set(renamed) ^ wanted)} key(s) unmatched: "
            f"{sorted(set(renamed) ^ wanted)[:5]}")
    return renamed


def _flatten_hessian(opt: dict, state: dict, names_per_group) -> dict:
    """Rebuild ivon2's per-parameter hessians into the flat per-group `hess`.

    `load_from_optimizer` slices `hess` by position along a group's `param_names`. A misordered hessian of the
    right size loads cleanly and then predicts at chance, so every stored hessian is checked against the shape
    of the parameter at its position (SystemExit on a mismatch).
    """
    if all("hess" in group for group in opt["param_groups"]):
        return opt
    if len(names_per_group) != len(opt["param_groups"]):
        raise SystemExit(f"{len(opt['param_groups'])} optimizer groups vs "
                f"{len(names_per_group)} in the param-name json")

    groups = []
    for gi, (group, names) in enumerate(zip(opt["param_groups"], names_per_group)):
        if len(group["params"]) != len(names):
            raise SystemExit(f"group {gi}: {len(group['params'])} params vs "
                    f"{len(names)} names")
        flat = []
        for pid, name in zip(group["params"], names):
            hess = opt["state"][pid]["hessian"]
            param = state[name.removeprefix("model.")]
            if hess.shape != param.shape:
                raise SystemExit(f"group {gi}: hessian {tuple(hess.shape)} does not match "
                        f"{name} {tuple(param.shape)} — the group order differs")
            flat.append(hess.flatten())
        groups.append({**{k: v for k, v in group.items() if k != "params"},
            "params": list(group["params"]), "param_names": names,
            "hess": torch.cat(flat)})
    return {"state": {}, "param_groups": groups}


def load_beit3_ivon_checkpoint(path: str | Path, hf_json: str | Path,
        unilm_json: str | Path | None = None):
    """``(state_dict, optimizer_state)`` ready for ``load_from_optimizer``.

    ``path`` is either a combined beit3 checkpoint or the ``_model.pth`` half of a
    published pair, whose ``_optimizer.pth`` sibling is then loaded alongside it.
    ``unilm_json`` is the task's unilm param-name json, read only when the keys turn
    out to need renaming — a published checkpoint is already in HF naming.
    """
    path = Path(path)
    raw = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if isinstance(raw, dict) and "model" in raw and "optimizer" in raw:
        state, opt = raw["model"], raw["optimizer"]
    else:
        opt_path = Path(str(path).replace("_model.pth", "_optimizer.pth"))
        if opt_path == path or not opt_path.exists():
            raise SystemExit(f"no optimizer half for {path} (looked for {opt_path})")
        state, opt = raw, torch.load(opt_path, map_location="cpu", weights_only=False)

    names_per_group = _hf_names(hf_json)
    state = _normalise_state(state, names_per_group, unilm_json, hf_json)
    return state, _flatten_hessian(opt, state, names_per_group)
