"""The parameter layout of the ViT and ResNet-18 IVON checkpoints (ivon-experiments' posteriors/train_map.py).

A checkpoint stores the IVON optimizer's groups without their parameter names, so a reader must rebuild the groups in
the training order to slice each group's flat `hess`. The trainer and the readers (adapters/vit_set, vitb_set,
medcnn_set) both call the functions here, so the order has one definition.

    N_CLASSES, SUQ_N_TRAIN       class count per model tag; Streamlining's ViT-B/16 sets with their train sizes
    resnet18_224(n)              the 224 px ResNet-18 with FRN + TLU
    apply_finetune_scope(m, t, s)   freeze the parameters outside a fine-tuning scope
    ivon_param_groups(m, t, wd)  the IVON groups in the training order

    groups = ivon_param_groups(net, "vitti4_cifar100", 1e-4)
"""
import torch

N_CLASSES = {"subtiny_cifar10": 10, "vitb16_cifar100": 100, "vitti4_cifar100": 100, "vits4_cifar100": 100,
    "vitb16_dtd": 47, "vitb16_resisc45": 45, "vitb16_imagenetr100": 100, "vitb16_suqcifar10": 10,
    "vitb16_suqcifar100": 100, "vitb16_isic2019": 8, "vitb16_eyepacs": 5, "resnet18_isic2019": 8,
    "resnet18_eyepacs": 5}
SUQ_N_TRAIN = {"vitb16_dtd": 1880, "vitb16_resisc45": 18900, "vitb16_imagenetr100": 11446,
    "vitb16_suqcifar10": 40000, "vitb16_suqcifar100": 40000, "vitb16_isic2019": 22799, "vitb16_eyepacs": 35126}
SUBTINY_TAGS = ("subtiny_cifar10", "vitti4_cifar100", "vits4_cifar100")


def resnet18_224(n_classes: int) -> torch.nn.Module:
    """ivon-experiments' torchvision ResNet-18 (common/models/resnet224.py) with FilterResponseNorm (FRN + TLU) in
    every norm slot and Identity activations: 7x7 stride-2 stem, max-pool, BasicBlocks, global average pool, `fc`."""
    from common.models.frn import FilterResponseNorm
    from common.models.resnet224 import resnet18
    return resnet18(activation=torch.nn.Identity, norm_layer=FilterResponseNorm, num_classes=n_classes)


def suq_subnetwork_names(model) -> set[str]:
    """Streamlining's Bayesian set: the classifier and the attention values of the last two blocks.

    On an HF ViT or BEiT-3 these are the value projections; the subtiny ViT fuses qkv into one tensor, so there the
    set takes the whole fused qkv of the last two blocks and the head."""
    if hasattr(model, "beit3"):
        n_layers = len(model.beit3.encoder.layers)
        last_two = {n_layers - 2, n_layers - 1}
        return {
            name for name, _ in model.named_parameters()
            if name.startswith("classifier")
            or any(f"encoder.layers.{i}.self_attn.value_proj." in name for i in last_two)
        }
    if hasattr(model, "config"):
        n_layers = model.config.num_hidden_layers
        last_two = {n_layers - 2, n_layers - 1}
        return {
            name for name, _ in model.named_parameters()
            if name.startswith("classifier")
            or any(f"encoder.layer.{i}.attention.attention.value." in name for i in last_two)
        }
    n_blocks = len(model.blocks)
    last_two = {n_blocks - 2, n_blocks - 1}
    return {
        name for name, _ in model.named_parameters()
        if name.startswith("head")
        or any(f"blocks.{i}.attn.qkv" in name for i in last_two)
    }


def suq_value_last2_names(model) -> set[str]:
    """SUQ's exact Bayesian set on a transformers-5 HF ViT: the classifier weight and bias and the value-projection
    weights (no bias) of the last two blocks. Raises SystemExit when a name is missing."""
    n_layers = model.config.num_hidden_layers
    keep = {"classifier.weight", "classifier.bias"} | {
        f"vit.layers.{i}.attention.v_proj.weight" for i in (n_layers - 2, n_layers - 1)}
    names = {n for n, _ in model.named_parameters()}
    if not keep <= names:
        raise SystemExit(f"suq_attn_last2_exact: {sorted(keep - names)} not in the model")
    return keep


def apply_finetune_scope(model, tag: str, scope: str) -> list[str]:
    """Freeze every parameter outside `scope` (full / suq_attn_last2 / suq_attn_last2_exact) of model `tag`.
    Returns the trainable parameter names; raises SystemExit for an unknown scope."""
    if not tag.startswith("vitb16") or scope == "full":
        return [n for n, _ in model.named_parameters()]
    if (tag, scope) == ("vitb16_cifar100", "suq_attn_last2"):
        keep = suq_subnetwork_names(model)
    elif tag in SUQ_N_TRAIN and scope == "suq_attn_last2_exact":
        keep = suq_value_last2_names(model)
    else:
        raise SystemExit(f"unknown FINETUNE_SCOPE {scope!r} for {tag}")
    for name, param in model.named_parameters():
        param.requires_grad_(name in keep)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert set(trainable) == keep, "freezing did not match the intended subnetwork"
    return trainable


def ivon_param_groups(model, tag: str, weight_decay: float) -> list[dict]:
    """The IVON parameter groups of model `tag`, in the training order; no-decay groups get weight decay 0.

    - ResNet-18 (`resnet18_*`): one group over every parameter in module order.
    - Subtiny ViTs (SUBTINY_TAGS): 0 decay, 1 no_wd (LayerNorm parameters and biases).
    - HF ViT: 0 backbone_decay, 1 backbone_nowd, 2 head_decay, 3 head_nowd (no_wd adds cls_token and the position
        embeddings). On Streamlining's sets (SUQ_N_TRAIN) only the trainable parameters enter and empty groups drop.
    """
    if tag.startswith("resnet18_"):
        params = dict(model.named_parameters())
        return [{"params": list(params.values()), "param_names": list(params), "weight_decay": weight_decay}]
    if tag in SUBTINY_TAGS:
        no_wd = set()
        for module_name, module in model.named_modules():
            if isinstance(module, torch.nn.LayerNorm):
                for pn, _ in module.named_parameters(recurse=False):
                    no_wd.add(f"{module_name}.{pn}" if module_name else pn)
        for pn, _ in model.named_parameters():
            if pn.endswith(".bias"):
                no_wd.add(pn)
        params = dict(model.named_parameters())
        buckets = [
            [n for n in params if n not in no_wd],   # decay
            [n for n in params if n in no_wd],       # no_wd
        ]
        return [
            {"params": [params[n] for n in bucket], "param_names": bucket,
                "weight_decay": 0.0 if idx == 1 else weight_decay}
            for idx, bucket in enumerate(buckets)
        ]

    no_wd = set()
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.LayerNorm):
            for pn, _ in module.named_parameters(recurse=False):
                no_wd.add(f"{module_name}.{pn}" if module_name else pn)
    for pn, _ in model.named_parameters():
        if pn.endswith(".bias") or "cls_token" in pn or "position_embeddings" in pn:
            no_wd.add(pn)

    head = {pn for pn, _ in model.named_parameters() if pn.startswith("classifier")}
    params = dict(model.named_parameters())
    if tag in SUQ_N_TRAIN:
        params = {n: p for n, p in params.items() if p.requires_grad}
    names = list(params)

    buckets = [
        [n for n in names if n not in no_wd and n not in head],   # backbone_decay
        [n for n in names if n in no_wd and n not in head],       # backbone_nowd
        [n for n in names if n in head and n not in no_wd],       # head_decay
        [n for n in names if n in head and n in no_wd],           # head_nowd
    ]
    assert sum(len(b) for b in buckets) == len(names), "parameter grouping lost tensors"
    return [
        {"params": [params[n] for n in bucket], "param_names": bucket,
            "weight_decay": 0.0 if idx in (1, 3) else weight_decay}
        for idx, bucket in enumerate(buckets) if bucket or tag not in SUQ_N_TRAIN
    ]
