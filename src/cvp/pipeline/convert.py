"""Automatic CVP twins: trace a torch model with torch.fx and give every node its moment rule from one table.

`convert(model, variances, policy, example)` traces the model (its leaf modules stay whole), maps every node to its
rule (`_module_maps()`, `FUNCTION_MAPS`, `METHOD_MAPS`; a policy may replace entries), places a VarianceScale at
every site of the family's `Policy` and returns a `ConvertedTwin`: x -> the logit ParamPair, with sites(), positions()
and fit-state loading by position. An op without a rule stops the build with every such op and where it occurs
(`Unmapped`). Policies: `CNN` (the IVON CNNs, the medical ResNet-18), `RN50` (ResNet-50), `VIT` (the CIFAR ViTs).
`place_scales` puts a Placement on a converted twin; `trace_map` gives the MAP network's graph, whose node
`twin.map_nodes[i]` holds the MAP value at site i (cvp.pipeline.split runs both graphs from and to a site);

    twin = convert(net, variances, CNN, torch.randn(1, 3, 32, 32))   # variances: {MAP parameter name: variance}
"""
import operator
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata

from cvp.models.cvp.activations import TLUCVP, ActivationFunctionCVP
from cvp.models.cvp.attention import attention_moments, output_projection
from cvp.models.cvp.config import MapMixin
from cvp.models.cvp.generic import VarianceScale
from cvp.models.cvp.linear import Conv2dCVP, LinearLayerCVP
from cvp.models.cvp.norms import FilterResponseNormCVP, LayerNormCVP
from cvp.models.cvp.pair import ParamPair, residual
from cvp.models.cvp.pooling import MaxPool2dCVP
from cvp.pipeline import placement as P
from cvp.pipeline.placement import Site


class Unmapped(Exception):
    """The ops without a rule: a list of (op, target, where)."""

    def __init__(self, missing: list[tuple[str, str, str]]):
        self.missing = missing
        super().__init__(f"{len(missing)} ops have no rule:\n" + "\n".join(f"  {o:14s} {t:28s} at {w}"
            for o, t, w in missing))


# ── the rule modules that core has no class for ───────────────────────────────

class Pad(nn.Module):
    """A zero pad of the mean and the variance."""

    def __init__(self, pad: nn.ZeroPad2d):
        super().__init__()
        self.pad = pad

    def forward(self, x: ParamPair) -> ParamPair:
        return ParamPair(self.pad(x.mean), self.pad(x.var))


class GlobalPool(nn.Module):
    """The average over H x W with the positions independent: Var = mean(var) / (H W)."""

    def forward(self, x: ParamPair) -> ParamPair:
        hw = x.mean.shape[2] * x.mean.shape[3]
        return ParamPair(x.mean.mean(dim=(2, 3), keepdim=True), x.var.mean(dim=(2, 3), keepdim=True) / hw)


class Param(nn.Module):
    """A parameter (`value`) with its posterior variance (`value_var`), as a ParamPair."""

    def __init__(self, mean: torch.Tensor, var: torch.Tensor):
        super().__init__()
        self.value, self.value_var = nn.Parameter(mean.detach().clone()), nn.Parameter(var.detach().clone())

    def forward(self) -> ParamPair:
        return ParamPair(self.value, self.value_var)


class AttentionContext(MapMixin, nn.Module):
    """The attention context of a fused-qkv attention (cvp.models.networks.Attention) under maps'
    attention_strategy: attention_moments over its q / k / v rows, before the output projection."""
    MAP_KIND = "attn"

    def __init__(self, qkv: nn.Linear, heads: int, scale: float, vd, path: str):
        super().__init__()
        d = qkv.out_features // 3
        self.heads, self.scale = heads, scale
        w, w_var = qkv.weight.chunk(3, 0), vd[f"{path}.qkv.weight"].chunk(3, 0)
        b, b_var = qkv.bias.chunk(3, 0), vd[f"{path}.qkv.bias"].chunk(3, 0)
        for i, name in enumerate("qkv"):
            lin = LinearLayerCVP(qkv.in_features, d)
            with torch.no_grad():
                lin.weight.copy_(w[i])
                lin.weight_var.copy_(w_var[i])
                lin.bias.copy_(b[i])
                lin.bias_var.copy_(b_var[i])
            setattr(self, name, lin)

    def forward(self, x: ParamPair) -> ParamPair:
        def pair(lin, attr):
            return ParamPair(getattr(lin, attr), getattr(lin, f"{attr}_var"))
        return attention_moments(x_q=x, x_kv=x, W_q=pair(self.q, "weight"), b_q=pair(self.q, "bias"),
            W_k=pair(self.k, "weight"), b_k=pair(self.k, "bias"), W_v=pair(self.v, "weight"),
            b_v=pair(self.v, "bias"), num_heads=self.heads, scale=self.scale,
            strategy=self.maps.attention_strategy, maps=self.maps)


class OutputProjection(nn.Module):
    """attention.output_projection under the maps of its attention (a reference, not a submodule)."""

    def __init__(self, proj: LinearLayerCVP, attention: AttentionContext):
        super().__init__()
        self.proj, self._attention = proj, [attention]

    def forward(self, ctx: ParamPair) -> ParamPair:
        return output_projection(ctx, self.proj, self._attention[0].maps)


# ── the rule table ───────────────────────────────────────────────────────────

def _conv(m: nn.Conv2d, path: str, vd) -> list:
    c = Conv2dCVP.from_cnn(m)
    with torch.no_grad():
        c.weight.copy_(m.weight)
        c.weight_var.copy_(vd[f"{path}.weight"])
        if m.bias is not None:
            c.bias.copy_(m.bias)
            c.bias_var.copy_(vd[f"{path}.bias"])
    return [("conv", c)]


def _linear(m: nn.Linear, path: str, vd) -> list:
    lin = LinearLayerCVP.from_linear(m)
    with torch.no_grad():
        lin.weight.copy_(m.weight)
        lin.weight_var.copy_(vd[f"{path}.weight"])
        if m.bias is not None:
            lin.bias.copy_(m.bias)
            lin.bias_var.copy_(vd[f"{path}.bias"])
    return [("linear", lin)]


def _layernorm(m: nn.LayerNorm, path: str, vd) -> list:
    ln = LayerNormCVP.from_layernorm(m)
    with torch.no_grad():
        ln.weight.copy_(m.weight)
        ln.weight_var.copy_(vd[f"{path}.weight"])
        ln.bias.copy_(m.bias)
        ln.bias_var.copy_(vd[f"{path}.bias"])
    return [("norm", ln)]


def _frn(m: nn.Module, path: str, vd) -> list:
    """FRN followed by its TLU max(y, tau) (ivon-experiments' FilterResponseNorm): two maps."""
    frn, tlu = FilterResponseNormCVP.from_frn(m), TLUCVP.from_tlu(m)
    with torch.no_grad():
        frn.gamma_var.copy_(vd[f"{path}.gamma"])
        frn.beta_var.copy_(vd[f"{path}.beta"])
        tlu.tau_var.copy_(vd[f"{path}.tau"])
    return [("frn", frn), ("tlu", tlu)]


def _attention(m: nn.Module, path: str, vd) -> list:
    ctx = AttentionContext(m.qkv, m.h, m.scale, vd, path)
    return [("attn", ctx), ("proj", OutputProjection(_linear(m.proj, f"{path}.proj", vd)[0][1], ctx))]


def _module_maps() -> dict:
    """{module class, or class name: rule(module, path, variances) -> [(role, rule module)]}; an empty list passes the
    input through. "FilterResponseNorm" names the FRN + TLU classes of ivon-experiments and cvp.models.networks."""
    from cvp.models.networks import Attention
    return {nn.Conv2d: _conv, nn.Linear: _linear, nn.LayerNorm: _layernorm, Attention: _attention,
        "FilterResponseNorm": _frn, nn.AdaptiveAvgPool2d: _adaptive_pool,
        nn.ZeroPad2d: lambda m, p, vd: [("pad", Pad(m))],
        nn.MaxPool2d: lambda m, p, vd: [("maxpool", MaxPool2dCVP.from_maxpool(m))],
        nn.Identity: lambda m, p, vd: []}


def _module_map(maps: dict, m: nn.Module):
    return maps.get(type(m), maps.get(type(m).__name__))


def _adaptive_pool(m: nn.AdaptiveAvgPool2d, path: str, vd) -> list:
    if m.output_size not in (1, (1, 1)):
        raise ValueError(f"{path}: AdaptiveAvgPool2d to {m.output_size}, the rule is the global pool")
    return [("pool", GlobalPool())]


def avg_pool(x: ParamPair, k: int) -> ParamPair:
    """k x k average pool with the positions independent: Var = avg_pool(var) / k^2."""
    return ParamPair(F.avg_pool2d(x.mean, k), F.avg_pool2d(x.var, k) / (k * k))


def cat(pairs: list, dim: int = 0) -> ParamPair:
    return ParamPair(torch.cat([p.mean for p in pairs], dim), torch.cat([p.var for p in pairs], dim))


def _relu_tlu(channels: int) -> nn.Module:
    """ReLU as a TLU at tau = 0 (tau_var 0): the CNN twins' rule for a ReLU."""
    return TLUCVP(channels)


# a function rule: (role, kind, make) with kind "fn" (make is the twin's function) or "module" (make(channels) is the
# rule module); METHOD_MAPS name the ParamPair methods a twin calls unchanged
FUNCTION_MAPS = {
    operator.add: ("add", "fn", residual),
    operator.iadd: ("add", "fn", residual),
    torch.cat: ("cat", "fn", cat),
    torch.flatten: ("shape", "fn", lambda x, *a, **k: x.flatten(*a, **k)),
    F.avg_pool2d: ("pool", "fn", avg_pool),
    F.gelu: ("act", "module", lambda c: ActivationFunctionCVP(nn.GELU())),
    F.relu: ("relu", "module", lambda c: ActivationFunctionCVP(nn.ReLU())),
    operator.getitem: ("shape", "fn", operator.getitem),
}
METHOD_MAPS = {"view", "flatten", "transpose", "reshape", "expand", "permute", "contiguous", "unsqueeze"}
STATIC = {("call_method", "size"), ("call_function", getattr), ("call_function", operator.getitem)}


# ── policies ─────────────────────────────────────────────────────────────────

@dataclass(eq=False)
class RNode:
    """One rule application of the twin graph: its node, role, MAP module path, channel count, input and user RNodes,
    its rule module (if any), its MAP node and, after a fold, the RNode it folded into."""
    node: fx.Node
    role: str
    path: str
    channels: int
    inputs: list = field(default_factory=list)
    users: list = field(default_factory=list)
    module: nn.Module | None = None
    src: fx.Node | None = None
    fold_into: "RNode | None" = None


@dataclass(frozen=True)
class At:
    """A site: a scale on the value of `value` for every consumer, or only on its edge into `into`."""
    site: Site
    value: RNode
    into: RNode | None = None


@dataclass(frozen=True)
class Policy:
    """A family's conversion: extra leaf module maps, function-rule replacements, place(rnodes, model) -> the sites
    in log_T order, and fold(rnodes) (graph rewrites before the sites, e.g. a ReLU folded into a TLU)."""
    name: str
    place: Callable
    modules: dict = field(default_factory=dict)
    functions: dict = field(default_factory=dict)
    fold: Callable | None = None


def _block_of(path: str, blocks: list[str]) -> str | None:
    return next((b for b in blocks if path == b or path.startswith(b + ".")), None)


def _out(r: RNode) -> bool:
    return any(u.role == "output" for u in r.users)


TOP = "(top level)"   # the path of an op in the model's own forward
CNN_BLOCKS = ("StackedResnetBlock", "StackedPreResnetBlock", "BasicBlock", "Bottleneck", "Transition")
HAND_ORDER = {   # the CNNs whose hand twin declares sites out of execution order: log_T order by top-level module
    "densenet_frn.DenseNet": ("dense", "trans", "bn", "conv1", TOP, "linear"),
    "resnet224.ResNet": ("conv1", "bn1", "layer", "maxpool", "avgpool", "fc"),
}


def _hand_rank(order: tuple, path: str) -> int:
    top = path.split(".")[0]
    return next(i for i, g in enumerate(order) if top == g or g != TOP and top.startswith(g))


def _cnn_fold(rn: list[RNode]) -> None:
    """relu(FRN + TLU) is a TLU with tau clamped at 0 (its variance kept where tau > 0); any other ReLU is a TLU at
    tau = 0."""
    for r in rn:
        if r.role != "relu":
            continue
        src = r.inputs[0]
        if src.role == "tlu" and len(src.users) == 1:
            tlu = src.module
            with torch.no_grad():
                tlu.tau_var.mul_((tlu.tau > 0).to(tlu.tau_var.dtype))
                tlu.tau.clamp_(min=0)
            r.fold_into = src
        else:
            r.module = _relu_tlu(r.channels)


def _cnn_place(rn: list[RNode], model: nn.Module) -> list[At]:
    """A scale before every FRN + TLU unit (norm_in, base) and on the logits (logit, base); the every-layer sites after
    every FRN (norm_out) and TLU (act_out), every conv output that enters no FRN (layer_out), every residual sum
    (residual), every other ReLU and every max pool (layer_out) and every average pool (pool_out). log_T order: the
    execution order, or HAND_ORDER of the top-level modules."""
    at = []
    for r in rn:
        name, c = r.path, r.channels
        if r.role == "frn":
            at += [At(Site(f"{name}:in", "norm_in", c, ("base",)), r.inputs[0], r),
                At(Site(f"{name}:mid", "norm_out", c), r)]
        elif r.role == "tlu":
            at.append(At(Site(f"{name}:out", "act_out", c), r))
        elif r.role == "conv" and not all(u.role == "frn" for u in r.users):
            at.append(At(Site(f"{name}:conv", "layer_out", c), r))
        elif r.role == "add":
            at.append(At(Site(f"{name}:sum", "residual", c), r))
        elif r.role == "relu" and r.fold_into is None:
            at.append(At(Site(f"{name}:relu", "layer_out", c), r))
        elif r.role == "pool":
            at.append(At(Site(f"{name}:pool", "pool_out", c), r))
        elif r.role == "maxpool":
            at.append(At(Site(f"{name}:maxpool", "layer_out", c), r))
        elif r.role == "linear" and _out(r):
            at.append(At(Site(f"{name}:logit", "logit", c, ("base",)), r))
    order = HAND_ORDER.get(f"{type(model).__module__.rsplit('.', 1)[-1]}.{type(model).__name__}")
    if order is not None:
        key = [(_hand_rank(order, (a.value if a.into is None else a.into).path), i) for i, a in enumerate(at)]
        at = [a for _, a in sorted(zip(key, at), key=lambda t: t[0])]
    blocks = [p for p, m in model.named_modules() if type(m).__name__ in CNN_BLOCKS]
    seen, out = set(), []
    for a in at:
        b = _block_of(a.value.path if a.into is None else a.into.path, blocks) if "base" in a.site.tags else None
        tag = ("block",) if b is not None and b not in seen and a.site.kind == "norm_in" else ()
        seen.add(b)
        out.append(At(Site(a.site.name, a.site.kind, a.site.channels, a.site.tags + tag), a.value, a.into))
    return out


VIT_GROUPS = ("pre_ln1", "post_attn", "pre_ln2", "pre_act", "post_ffn")
VIT_EXT = ("ln1_out", "ctx_out", "attn_out", "ln2_out", "act_out", "ffn_out")


def _vit_place(rn: list[RNode], model: nn.Module) -> list[At]:
    """The CIFAR ViTs' 11n + 4 layout (placement.vit_sites): per block a scale before and after both LayerNorms, on
    the attention context, on both residual branches and sums, before and after the GELU; the embedding sum, the final
    LayerNorm's input and output and the logits; last, the cut site cls_out (the head input: the CLS token after the
    final LayerNorm), in no layout. Channels 0 (the twin class sizes them)."""
    def blk(path):
        return int(path.split(".")[1])
    named = {}
    for r in rn:
        if r.role == "norm" and r.path == "norm":
            named["pre_final_ln"] = At(Site("pre_final_ln", "norm_in", 0, ("base",)), r.inputs[0], r)
            named["final_out"] = At(Site("final_out", "norm_out"), r)
        elif r.role == "norm":
            k, i = r.path.rsplit(".", 1)[1][-1], blk(r.path)
            named[f"pre_ln{k}.{i}"] = At(Site(f"pre_ln{k}.{i}", "norm_in", 0, ("base",) + (("block",) if k == "1"
                else ())), r.inputs[0], r)
            named[f"ln{k}_out.{i}"] = At(Site(f"ln{k}_out.{i}", "norm_out"), r)
        elif r.role == "attn":
            named[f"ctx_out.{blk(r.path)}"] = At(Site(f"ctx_out.{blk(r.path)}", "attn_ctx"), r)
        elif r.role == "act":
            i = blk(r.path)
            named[f"pre_act.{i}"] = At(Site(f"pre_act.{i}", "act_in", 0, ("base",)), r.inputs[0], r)
            named[f"act_out.{i}"] = At(Site(f"act_out.{i}", "act_out"), r)
        elif r.role == "add" and any(x.role == "param" for x in r.inputs):
            named["embed_out"] = At(Site("embed_out", "embed"), r)
        elif r.role == "add":
            branch = next(x for x in r.inputs if len(x.users) == 1)   # the skip operand has other users
            i, b = blk(r.path), "attn" if branch.role == "proj" else "ffn"
            named[f"{b}_out.{i}"] = At(Site(f"{b}_out.{i}", "branch"), branch)
            named[f"post_{b}.{i}"] = At(Site(f"post_{b}.{i}", "residual", 0, ("base",)), r)
        elif r.role == "linear" and _out(r):
            named["pre_logit"] = At(Site("pre_logit", "logit", 0, ("base",)), r)
        elif r.role == "shape" and r.inputs and r.inputs[0].role == "norm" and r.inputs[0].path == "norm":
            named["cls_out"] = At(Site("cls_out", "pool_out", 0, ("cut",)), r)
    n = len(model.blocks)
    order = [f"{g}.{i}" for g in VIT_GROUPS for i in range(n)] + ["pre_final_ln", "pre_logit"] + \
        [f"{g}.{i}" for g in VIT_EXT for i in range(n)] + ["embed_out", "final_out", "cls_out"]
    if sorted(order) != sorted(named):
        raise Unmapped([("site", s, "the 11n + 4 layout and cls_out") for s in sorted(set(order) ^ set(named))])
    return [named[s] for s in order]


def _rn50_place(rn: list[RNode], model: nn.Module) -> list[At]:
    """ResNet-50's four scale vectors (placement.rn50_sites, <vector>:<slot>): the CNN sites renamed, plus the frozen
    log_T_post slot of the logits."""
    blocks = [p for p, m in model.named_modules() if type(m).__name__ == "_Bottleneck"]
    ds = [b for b in blocks if model.get_submodule(b).downsample is not None]

    def slot(path: str) -> str:
        if path == "bn1":
            return "pre_stem_bn"
        b = _block_of(path, blocks)
        return f"pre_ds.{ds.index(b)}" if path.endswith("downsample.1") else             f"pre_{path.rsplit('.', 1)[1]}.{blocks.index(b)}"
    named = {}
    for a in _cnn_place(rn, model):
        path, role = a.site.name.rsplit(":", 1)
        if role in ("in", "mid", "out"):
            name, kind, tags = {"in": (f"log_T:{slot(path)}", "norm_in", ("base",)),
                "mid": (f"log_T_post:{slot(path)}", "norm_out", ()),
                "out": (f"log_T_out:tlu_{slot(path)}", "act_out", ())}[role]
            tags += ("block",) if role == "in" and slot(path).startswith("pre_bn1.") else ()
        elif role == "sum":
            name, kind, tags = f"log_T_res:post_block.{blocks.index(path)}", "residual", ()
        else:
            name, kind, tags = {"maxpool": ("log_T_out:stem_pool", "pool_out", ()), "pool": ("log_T_out:avg_pool",
                "pool_out", ()), "logit": ("log_T:pre_logit", "logit", ("base",))}[role]
        named[name] = At(Site(name, kind, 0, tags), a.value, a.into)
        if role == "logit":
            named["log_T_post:pre_logit"] = At(Site("log_T_post:pre_logit", "norm_out", 0, ("frozen",)), a.value)
    order = [s.name for s in P.rn50_sites(len(blocks))]
    if sorted(order) != sorted(named):
        raise Unmapped([("site", s, "the ResNet-50 layout") for s in sorted(set(order) ^ set(named))])
    return [named[s] for s in order]


CNN = Policy("cnn", _cnn_place, functions={F.relu: ("relu", "module", _relu_tlu)}, fold=_cnn_fold)
RN50 = Policy("rn50", _rn50_place)
VIT = Policy("vit", _vit_place)


# ── the converter ────────────────────────────────────────────────────────────

class _Tracer(fx.Tracer):
    def __init__(self, maps: dict):
        super().__init__()
        self.maps = maps

    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        return _module_map(self.maps, m) is not None or super().is_leaf_module(m, qualname)


def trace_map(model: nn.Module, policy: Policy) -> fx.GraphModule:
    """The MAP network's graph as convert traces it (the policy's leaf modules whole): its node names are the ones
    ConvertedTwin.map_nodes names."""
    return fx.GraphModule(model, _Tracer({**_module_maps(), **policy.modules}).trace(model))


def _trace(model: nn.Module, policy: Policy, example: torch.Tensor) -> tuple[fx.GraphModule, dict, dict]:
    gm = trace_map(model, policy)
    ShapeProp(gm).propagate(example)
    return gm, {**_module_maps(), **policy.modules}, {**FUNCTION_MAPS, **policy.functions}


def _where(n: fx.Node) -> str:
    stack = n.meta.get("nn_module_stack") or {}
    return list(stack.values())[-1][0] if stack else TOP


def _target(n: fx.Node, gm: fx.GraphModule) -> str:
    if n.op == "call_module":
        return type(gm.get_submodule(n.target)).__name__
    return n.target if isinstance(n.target, str) else getattr(n.target, "__name__", str(n.target))


def _tensor(n: fx.Node) -> bool:
    return isinstance(n.meta.get("tensor_meta"), TensorMetadata)


def _channels(n: fx.Node) -> int:
    shape = n.meta["tensor_meta"].shape
    return shape[1] if len(shape) == 4 else shape[-1]


def _rule_key(n: fx.Node, gm, modules, functions, pairs: set) -> tuple[str, object] | None:
    """(kind, rule) of a MAP node, or None if it has none; kind: placeholder, param, module, function, method, static,
    output."""
    carries = any(a in pairs for a in n.all_input_nodes)
    if n.op == "placeholder":
        return ("placeholder", None)
    if n.op == "output":
        return ("output", None)
    if n.op == "get_attr":
        return ("param", None)
    if not carries:
        return ("static", None)
    if not _tensor(n):
        return ("static", None) if (n.op, n.target) in STATIC else None
    if n.op == "call_module":
        rule = _module_map(modules, gm.get_submodule(n.target))
        return None if rule is None else ("module", rule)
    if n.op == "call_function":
        rule = functions.get(n.target)
        return None if rule is None else ("function", rule)
    if n.op == "call_method":
        return ("method", None) if n.target in METHOD_MAPS else None
    return None


def unmapped(model: nn.Module, policy: Policy, example: torch.Tensor) -> list[tuple[str, str, str]]:
    """Every op of the traced model without a rule: (op, target, where), in graph order."""
    gm, modules, functions = _trace(model, policy, example)
    pairs, missing = set(), []
    for n in gm.graph.nodes:
        key = _rule_key(n, gm, modules, functions, pairs)
        if key is None:
            missing.append((n.op, _target(n, gm), _where(n)))
        if key is None or key[0] in ("placeholder", "param", "module", "function", "method"):
            pairs.add(n)   # an op without a rule still carries a pair: the ops after it are checked too
    return missing


class _Vars(dict):
    """The posterior variances, recording every name a rule reads."""

    def __init__(self, *args):
        super().__init__(*args)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)


class ConvertedTwin(nn.Module):
    """A converted twin: net (the fx.GraphModule, x -> logit ParamPair), sites() in log_T order, positions() (the
    scales of the layout in use: every site, or the base sites after place_scales of a base-only placement or of None,
    as the hand twins build). A twin that convert traced also holds its policy and map_nodes: per site, the name of the
    node of trace_map's MAP graph whose value is the site's value (None where no MAP node ends there: a scale on one
    edge only, or a value inside a MAP module); the twins of convert_hf hold neither (None)."""

    def __init__(self, net: fx.GraphModule, sites: list[Site], scales: list[nn.Module], policy: Policy | None = None,
            map_nodes: list[str | None] | None = None):
        super().__init__()
        self.net = net
        self._sites, self._scales = sites, scales
        self.policy, self.map_nodes = policy, map_nodes
        self._layout = [i for i, s in enumerate(sites) if "cut" not in s.tags]
        self.register_buffer("_mask", torch.zeros(len(scales)))

    def forward(self, x: torch.Tensor) -> ParamPair:
        return self.net(x)

    def sites(self) -> list[Site]:
        return list(self._sites)

    def positions(self) -> list[VarianceScale]:
        return [self._scales[i] for i in self._layout]

    def layout(self) -> list[int]:
        """The site index of each position."""
        return list(self._layout)

    def n_temperatures(self) -> int:
        return sum(m.log_T.numel() for m in self._scales if m.log_T.requires_grad)

    def _groups(self) -> dict[str, list[int]]:
        """{fit-state key: layout positions}: one "log_T" vector over the layout, or one per <vector>: prefix of the
        site names (ResNet-50's log_T / log_T_post / log_T_res / log_T_out)."""
        names = [self._sites[i].name for i in self._layout]
        if not all(":" in n for n in names):
            return {"log_T": list(range(len(names)))}
        groups: dict[str, list[int]] = {}
        for j, n in enumerate(names):
            groups.setdefault(n.split(":", 1)[0], []).append(j)
        return groups

    def _per_channel(self) -> bool:
        return any(m.mode == "scale" and m.log_T.numel() > 1 for m in self.positions())

    def vector_state(self) -> dict:
        """The fit state of the mask twins (ViTs, spec models, ResNet-50): one scalar per layout position, by key. With
        per-channel scales, the hand twins' per-channel format: the key's vector of zeros, and <key>_vec.<j> per
        position j of that key (zeros where the position does not train). With an offset act at any position, the
        CNNs' {position index: log_T} (an affine or affstd position holds the pair [log T, b])."""
        pos = self.positions()
        if any(m.mode != "scale" for m in pos):
            return {i: m.log_T.detach().cpu().clone() for i, m in enumerate(pos)}
        if not self._per_channel():
            return {k: torch.cat([pos[j].log_T.detach().cpu().reshape(1) for j in js]) for k, js in self._groups().items()}
        out = {}
        for k, js in self._groups().items():
            out[k] = torch.zeros(len(js))
            for i, j in enumerate(js):
                t = pos[j].log_T.detach().cpu()
                out[f"{k}_vec.{i}"] = t.clone() if t.numel() > 1 else torch.zeros(pos[j].channels)
        return out

    def load_temperatures(self, state: dict) -> None:
        """A fit state into the layout positions: {position index: log_T} (the CNNs, an offset act, a cached logit
        scalar), the vectors of vector_state, where a position the mask does not train stays at T = 1, or the
        per-channel format of vector_state (its scalar vectors must be zero). A "_mask" entry (stored spec fits)
        replaces the placement's mask first, as it does in the hand twins."""
        pos, groups = self.positions(), self._groups()
        vec = {k for k in state if isinstance(k, str) and "_vec." in k}
        with torch.no_grad():
            if "_mask" in state:
                if state["_mask"].shape != (len(pos),):
                    raise KeyError(f"fit state _mask {tuple(state['_mask'].shape)}: {len(pos)} positions")
                for j, i in enumerate(self._layout):
                    self._mask[i] = state["_mask"][j]
            for k, v in state.items():
                if k == "_mask":
                    continue
                if isinstance(k, int):
                    pos[k].log_T.copy_(v.reshape(pos[k].log_T.shape))
                    continue
                g, i = k.rsplit("_vec.", 1) if k in vec else (k, None)
                if g not in groups or (i is None and v.shape != (len(groups[g]),)) or (i is not None
                        and int(i) >= len(groups[g])):
                    raise KeyError(f"fit state {k!r} {tuple(v.shape)}: the twin's vectors are "
                        f"{ {g: len(js) for g, js in groups.items()} }")
                if i is None and any(n.startswith(f"{g}_vec.") for n in vec):
                    if v.any():
                        raise ValueError(f"fit state {k!r}: a per-channel state with a nonzero scalar vector")
                    continue
                for n, j in ([(int(i), groups[g][int(i)])] if i is not None else enumerate(groups[g])):
                    t = (v if i is not None else v[n]).to(self._mask.device) * self._mask[self._layout[j]]
                    if t.numel() != pos[j].log_T.numel() and not t.any():
                        continue   # an untrained position of a per-channel state: zeros, the scalar stays at T = 1
                    pos[j].log_T.copy_(t.reshape(pos[j].log_T.shape))


def convert(model: nn.Module, variances: dict[str, torch.Tensor], policy: Policy, example: torch.Tensor,
        maps=None) -> ConvertedTwin:
    """The CVP twin of `model` (eval mode) with the posterior `variances` (every one must be read) under the global
    maps, or a MapSet `maps` attached. Raises Unmapped if an op has no map."""
    missing = unmapped(model, policy, example)
    if missing:
        raise Unmapped(missing)
    gm, modules, functions = _trace(model, policy, example)
    vd, g, root = _Vars(variances), fx.Graph(), {}
    env: dict[fx.Node, fx.Node] = {}
    rnode: dict[fx.Node, RNode] = {}
    pairs: set = set()
    rn: list[RNode] = []

    def add(node, role, path, src, module=None):
        r = RNode(node, role, path, _channels(src) if _tensor(src) else 0,
            [rnode[a] for a in src.all_input_nodes if a in rnode], module=module, src=src)
        for i in r.inputs:
            i.users.append(r)
        rn.append(r)
        return r

    for n in gm.graph.nodes:
        kind, rule = _rule_key(n, gm, modules, functions, pairs)
        args = fx.map_arg(n.args, lambda a: env[a])
        kwargs = fx.map_arg(n.kwargs, lambda a: env[a])
        if kind == "placeholder":
            p = g.placeholder(n.name)
            env[n] = g.call_function(ParamPair.from_mean, (p,))
            rnode[n] = add(env[n], "input", "", n)
        elif kind == "param":
            key = f"params.{n.target.replace('.', '_')}"
            root[key] = Param(gm.get_parameter(n.target), vd[n.target])
            env[n] = g.call_module(key)
            rnode[n] = add(env[n], "param", n.target, n)
        elif kind == "module":
            steps = rule(gm.get_submodule(n.target), n.target, vd)
            x, prev = args[0], rnode[n.args[0]]
            for role, m in steps:
                key = n.target if len(steps) == 1 else f"{n.target}.{role}"
                root[key] = m
                x = g.call_module(key, (x,))
                r = RNode(x, role, n.target, _channels(n), [prev], module=m, src=n)
                prev.users.append(r)
                rn.append(r)
                prev = r
            env[n], rnode[n] = x, prev
        elif kind == "function" and rule[1] == "module":
            m = rule[2](_channels(n))
            key = f"{_where(n)}.{n.name}" if _where(n) != TOP else n.name
            root[key] = m
            env[n] = g.call_module(key, (args[0],))
            rnode[n] = add(env[n], rule[0], _where(n), n, m)
        elif kind == "function":
            env[n] = g.call_function(rule[2], args, kwargs)
            rnode[n] = add(env[n], rule[0], _where(n), n)
        elif kind == "method":
            env[n] = g.call_method(n.target, args, kwargs)
            rnode[n] = add(env[n], "shape", _where(n), n)
        elif kind == "static":
            env[n] = g.node_copy(n, lambda a: env[a])
        else:   # output
            env[n] = g.output(args[0])
            out = RNode(env[n], "output", "", 0, [rnode[n.args[0]]])
            rnode[n.args[0]].users.append(out)
        if kind in ("placeholder", "param", "module", "function", "method"):
            pairs.add(n)
    if vd.read != set(variances):
        raise ValueError(f"{len(set(variances) - vd.read)} posterior variances unused: "
            f"{sorted(set(variances) - vd.read)[:5]}")
    if policy.fold is not None:
        policy.fold(rn)
    folded = {r.fold_into: r for r in rn if r.fold_into is not None}   # a TLU -> the ReLU folded into it
    for r in rn:   # a folded node passes its input through; a replaced rule module takes its slot
        if r.fold_into is not None:
            r.node.replace_all_uses_with(r.fold_into.node)
            g.erase_node(r.node)
        elif r.module is not None and r.node.op == "call_module" and root[r.node.target] is not r.module:
            root[r.node.target] = r.module
    rn = [r for r in rn if r.fold_into is None]
    at = policy.place(rn, model)
    scales, latest = [], {}
    for i, a in enumerate(at):
        root[f"scales.{i}"] = VarianceScale(a.site.channels or a.value.channels)
        scales.append(root[f"scales.{i}"])
    for i, a in [(i, a) for i, a in enumerate(at) if a.into is None]:
        src = a.value.node
        with g.inserting_after(src):
            s = g.call_module(f"scales.{i}", (src,))
        src.replace_all_uses_with(s, delete_user_cb=lambda u, s=s: u is not s)
        latest[src] = s
    for i, a in [(i, a) for i, a in enumerate(at) if a.into is not None]:
        cur, dst = latest.get(a.value.node, a.value.node), a.into.node
        if cur not in dst.all_input_nodes:
            raise RuntimeError(f"site {a.site.name}: {a.into.path} does not read {a.value.path} directly")
        with g.inserting_before(dst):
            s = g.call_module(f"scales.{i}", (cur,))
        dst.replace_input_with(cur, s)
    g.lint()
    twin = ConvertedTwin(fx.GraphModule(root, g), [a.site for a in at], scales, policy,
        [_map_node(a, rnode, folded) for a in at])
    twin = twin.to(next(model.parameters()).device).eval()
    if maps is not None:
        from cvp.models.cvp.config import attach
        attach(twin, maps)
    return twin


def _map_node(a: At, rnode: dict, folded: dict) -> str | None:
    """The name of the MAP node whose value is the value at site `a`: the node whose last map step is the site's value
    (a ReLU folded into a TLU: the ReLU's node); None for a scale on one edge only or a value inside a MAP module."""
    if a.into is not None:
        return None
    r = folded.get(a.value, a.value)
    return r.src.name if r.src is not None and rnode.get(r.src) is r else None


def place_scales(twin: ConvertedTwin, scales) -> ConvertedTwin:
    """Freeze the twin and pick its layout as the hand twins do (placement.layout; None: the base sites); a Placement
    trains its sites (placement.apply_scales, _mask marks them). Every other scale stays at T = 1. Raises on a mode
    string, on a per-channel offset or affine act and on a per-channel placement over a scale without a channel count."""
    for p in twin.parameters():
        p.requires_grad_(False)
    sites = twin.sites()
    if scales is None:
        twin._layout = [i for i, s in enumerate(sites) if "base" in s.tags]
        return twin
    if not isinstance(scales, P.Placement):
        raise NotImplementedError(f"converter twins take a Placement or None, not {scales!r}")
    picked = [P.picks(scales, s) for s in sites]
    if scales.shape == "channel" and scales.act != "scale":
        raise NotImplementedError(f"placement {scales.name!r}: a per-channel offset or affine scale")
    if scales.shape == "channel" and any(on and m.channels < 2 for on, m in zip(picked, twin._scales)):
        raise NotImplementedError(f"placement {scales.name!r}: per-channel scales at sites without a channel count")
    names = {s.name for s in P.layout(sites, scales)}
    twin._layout = [i for i, s in enumerate(sites) if s.name in names]
    P.apply_scales(twin.positions(), [picked[i] for i in twin._layout], scales)
    for i in twin._layout:
        twin._mask[i] = float(picked[i])
    return twin


def map_calls(twin: nn.Module, *inputs) -> list[tuple[str, str]]:
    """(map kind, map name) of every moment-map layer call of one forward, in the order the calls begin: the map per
    node of a twin, hand-written or converted (names.map_call translates the names the twin fixtures store)."""
    calls, hooks = [], []
    for m in twin.modules():
        if isinstance(m, MapMixin):
            impl = getattr(m, "_forward_fn", None)
            name = ("attention" if m.MAP_KIND == "attn" else getattr(m, "map_name", None)
                or (impl.__name__ if impl is not None else type(m).__name__))
            hooks.append(m.register_forward_pre_hook(lambda mod, i, k=m.MAP_KIND, s=name: calls.append((k, s))))
    try:
        with torch.no_grad():
            twin(*inputs)
    finally:
        for h in hooks:
            h.remove()
    return calls
