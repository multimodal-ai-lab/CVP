"""Scale placements over a twin's sites.

A CVP twin carries its variance scales at sites, and ModelAdapter.sites(seed) lists them in the twin's log_T order. A
Placement says which sites train and how. Each family compiles a placement once into its own mechanism
(ModelAdapter.build_twin): a converted twin's VarianceScale modules (apply_scales, through convert.place_scales) or a
trainable mask over a VLM spec layout (mask). PLACEMENTS holds the named placements; their names are the twin methods'
suffixes.
A placement compiles to the base layout when it selects only base sites, else to every site. The spec layouts below
follow the twins' slot orders (the _make_masks* docstrings in cvp.models.twins).
"""
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

PRENL_KINDS = ("norm_in", "act_in", "logit")   # the prenl placement: the var_cvp sites of every family
SHAPES = ("scalar", "channel")
ACTS = ("scale", "offset", "affine", "affstd")
OFFSET_B0 = -8.0   # the initial b of an offset (softplus(b) = 3.4e-4)


@dataclass(frozen=True)
class Site:
    """One scale site of a twin: name, kind, channels (the per-channel width; 0: the family's class sizes it), tags.

    kind: norm_in (before a normalisation, or before a CNN's FRN + TLU unit), act_in (before an activation), logit,
    norm_out, act_out, residual, branch (a residual branch's output), pool_out, embed, attn_ctx (the attention
    context) or layer_out. tags: base (a slot of the family's base layout), block (the block placement's site of a
    block), frozen (a slot that no placement trains, e.g. NLVR2's pooler slot), cut (a cut site for split forwards
    only: in no layout, its scale stays at T = 1) and lang / vis (the VLM modality).
    """
    name: str
    kind: str
    channels: int = 0
    tags: tuple = ()


@dataclass(frozen=True)
class Placement:
    """Which sites train and how: select(site) -> bool (a frozen site never trains), shape "scalar" / "channel", act
    "scale" (T^2 var), "offset" (var + softplus(b)), "affine" (T^2 var + softplus(b)) or "affstd"
    ((T sigma + softplus(b))^2), tie (the VLMs: each vis site shares the scale of its lang site, one scale per site
    for both modalities) and name (the twin method's suffix and the fit's `scales`)."""
    select: Callable[[Site], bool]
    shape: str = "scalar"
    act: str = "scale"
    name: str = ""
    tie: bool = False

    def __post_init__(self):
        if self.shape not in SHAPES or self.act not in ACTS:
            raise ValueError(f"placement {self.name!r}: shape {self.shape!r} / act {self.act!r}")


def _prenl(s: Site) -> bool:
    return s.kind in PRENL_KINDS


def _every(s: Site) -> bool:
    return True


def _noattn(s: Site) -> bool:
    return s.kind != "attn_ctx"


PLACEMENTS = {p.name: p for p in (
    Placement(_prenl, name="prenl"),
    Placement(_prenl, shape="channel", name="prenl_chan"),
    Placement(lambda s: s.kind == "logit", name="logit"),
    Placement(lambda s: "block" in s.tags or s.kind == "logit", name="block"),
    Placement(lambda s: "base" in s.tags, name="base"),
    Placement(_every, name="all_sites"),
    Placement(_every, name="all_sites_tied", tie=True),
    Placement(_noattn, name="layer_noattn"),
    *(Placement(_prenl, act=a, name=f"prenl_{a}") for a in ACTS[1:]),
    *(Placement(_every, act=a, name=f"layer_{a}") for a in ACTS[1:]),
    *(Placement(_noattn, act=a, name=f"layer_noattn_{a}") for a in ACTS[1:]),
)}


def picks(placement: Placement, site: Site) -> bool:
    """The placement trains this site: it selects it and the site is not frozen or a cut site."""
    return bool(placement.select(site)) and not {"frozen", "cut"} & set(site.tags)


def layout(sites: list[Site], placement: Placement) -> list[Site]:
    """The sites of the layout the placement compiles to: the base sites if it selects base sites only, else all but
    the cut sites."""
    chosen = [s for s in sites if picks(placement, s)]
    if not chosen:
        raise ValueError(f"placement {placement.name!r} selects no site")
    return [s for s in sites if "base" in s.tags] if all("base" in s.tags for s in chosen) else \
        [s for s in sites if "cut" not in s.tags]


def mask(sites: list[Site], placement: Placement) -> list[bool]:
    """The trainable-position mask over the placement's layout (the spec twins' trainable_mask)."""
    return [picks(placement, s) for s in layout(sites, placement)]


def apply_scales(scales: list[nn.Module], picked: list[bool], placement: Placement) -> None:
    """A placement on VarianceScale modules (a converted twin's scales): a picked site trains its act at
    the placement's shape (scale T = 1, offset b = OFFSET_B0, affine / affstd the pair [log T, b] = [0, OFFSET_B0]);
    every other site holds a frozen scalar scale at T = 1 (the identity)."""
    if len(scales) != len(picked):
        raise ValueError(f"{len(scales)} scales, {len(picked)} sites")
    for m, on in zip(scales, picked):
        dev = m.log_T.device
        n = m.channels if on and placement.shape == "channel" else 1
        act = placement.act if on else "scale"
        if act == "scale":
            init = torch.zeros(n, device=dev)
        elif act == "offset":
            init = torch.full((n,), OFFSET_B0, device=dev)
        else:
            init = torch.tensor([0.0, OFFSET_B0], device=dev) if n == 1 else torch.stack(
                [torch.zeros(n, device=dev), torch.full((n,), OFFSET_B0, device=dev)])
        m.mode = act
        m.log_T = nn.Parameter(init, requires_grad=on)


# ── spec layouts (the _make_masks* docstrings) ───────────────────────────────

def _per_block(n: int, groups, tags: tuple = ()) -> list[Site]:
    """n sites per (name, kind) group, groups in order; pre_ln1 carries the block tag."""
    return [Site(f"{g}.{i}", k, 0, tags + (("block",) if g == "pre_ln1" else ())) for g, k in groups for i in range(n)]


VIT_BASE = (("pre_ln1", "norm_in"), ("post_attn", "residual"), ("pre_ln2", "norm_in"), ("pre_act", "act_in"),
    ("post_ffn", "residual"))


def vit_sites(n: int, every: str) -> list[Site]:
    """A ViT's 5n + 2 base layout and its every-layer extension: "11n+4" (twins.cifar10, adapters/vit_set: with the
    attention-context site) or "10n+4" (twins.cifar100, adapters/vitb_set: var_all_positions_full)."""
    base = _per_block(n, VIT_BASE, ("base",)) + [Site("pre_final_ln", "norm_in", 0, ("base",)),
        Site("pre_logit", "logit", 0, ("base",))]
    if every == "11n+4":
        ext = _per_block(n, (("ln1_out", "norm_out"), ("ctx_out", "attn_ctx"), ("attn_out", "branch"),
            ("ln2_out", "norm_out"), ("act_out", "act_out"), ("ffn_out", "branch"))) + [Site("embed_out", "embed"),
            Site("final_out", "norm_out")]
    elif every == "10n+4":
        ext = _per_block(n, (("attn_br", "branch"), ("ffn_br", "branch"), ("act_out", "act_out"),
            ("ln1_out", "norm_out"), ("ln2_out", "norm_out"))) + [Site("final_ln_out", "norm_out"),
            Site("embed_out", "embed")]
    else:
        raise ValueError(f"every-layer layout {every!r}")
    return base + ext


def _dual(n: int, groups, tags: tuple = ()) -> list[Site]:
    """Per group: n language sites, then n vision sites."""
    return [Site(f"{g}_{mod}.{i}", k, 0, tags + (mod,) + (("block",) if g == "pre_ln1" else ()))
        for g, k in groups for mod in ("lang", "vis") for i in range(n)]


def dual_sites(n: int, spec: str) -> list[Site]:
    """The VLMs' 10N + 5 dual base layout (lang then vis per encoder group) and the every-layer extension of the spec:
    "beitnlvr2" / "beitvqa" (22N + 10) or "viltvqa" (20N + 10); NLVR2's slot 10N + 1 (no pooler tanh) is frozen."""
    pool = Site("pool_slot", "act_in", 0, ("base", "frozen")) if spec == "beitnlvr2" else \
        Site("pre_pool_act", "act_in", 0, ("base",))
    base = _dual(n, VIT_BASE, ("base",)) + [Site("pre_final_ln", "norm_in", 0, ("base",)), pool,
        Site("post_pool", "pool_out", 0, ("base",)), Site("pre_head_act", "act_in", 0, ("base",)),
        Site("pre_logit", "logit", 0, ("base",))]
    if spec in ("beitnlvr2", "beitvqa"):
        head = ("head_norm1_out", "head_dense1_out") if spec == "beitnlvr2" else ("pool_ln_out", "head_fc0_out")
        ext = _dual(n, (("ln1_out", "norm_out"), ("attn_br", "branch"), ("ln2_out", "norm_out"), ("act_out", "act_out"),
            ("fln_out", "norm_out"), ("ffn_br", "branch"))) + [Site("embed_lang", "embed", 0, ("lang",)),
            Site("embed_vis", "embed", 0, ("vis",)), Site(head[0], "norm_out"), Site(head[1], "layer_out"),
            Site("head_act_out", "act_out")]
    elif spec == "viltvqa":
        ext = _dual(n, (("branch_attn", "branch"), ("branch_ffn", "branch"), ("post_act", "act_out"),
            ("ln1_out", "norm_out"), ("ln2_out", "norm_out"))) + [Site("embed_out_lang", "embed", 0, ("lang",)),
            Site("embed_out_vis", "embed", 0, ("vis",)), Site("final_ln_out", "norm_out"), Site("head_in", "layer_out"),
            Site("head_act_out", "act_out")]
    else:
        raise ValueError(f"dual layout of {spec!r}")
    return base + ext


def rn50_sites(n: int) -> list[Site]:
    """The ResNet-50 twin's four vectors, named <vector>:<slot>: log_T (3n + 6, the base layout), log_T_post (after
    every FRN; its logit slot frozen), log_T_res (after every residual sum), log_T_out (3n + 7, after every TLU and
    both pools)."""
    pre = [(f"pre_bn{k}", "norm_in") for k in (1, 2, 3)]
    slots = [(f"{g}.{i}", kind) for g, kind in pre for i in range(n)] + [(f"pre_ds.{i}", "norm_in") for i in range(4)] \
        + [("pre_stem_bn", "norm_in")]
    log_t = [Site(f"log_T:{s}", k, 0, ("base",) + (("block",) if s.startswith("pre_bn1.") else ())) for s, k in slots]
    post = [Site(f"log_T_post:{s}", "norm_out") for s, _ in slots]
    out = [Site(f"log_T_out:tlu_{s}", "act_out") for s, _ in slots] + [Site("log_T_out:stem_pool", "pool_out"),
        Site("log_T_out:avg_pool", "pool_out")]
    return (log_t + [Site("log_T:pre_logit", "logit", 0, ("base",))] + post
        + [Site("log_T_post:pre_logit", "norm_out", 0, ("frozen",))]
        + [Site(f"log_T_res:post_block.{i}", "residual") for i in range(n)] + out)
