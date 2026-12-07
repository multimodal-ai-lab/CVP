"""The pipeline's methods and their name grammar; base.py holds the interface.

    paper methods      map, map_T, map_VS (point.py); cvp, cvp_k1, streamlining, streamlining_k1 (twin.py); bdk, ledd,
                    pend2 (student.py)
    <rules>_<p>     a twin method under the rule set <rules> (sl is Streamlining's) and the placement <p>: k1 (every
                    scale at kappa = 1), layer (the adapter's cvp_placement) or a placement.PLACEMENTS name
    _n<N>           a budget method: its fit rows a nested subset of N pool rows (base.budget_split)
    _obj-<o>, _on-<d>, _stop-<r>   last, the fit settings of a fitted method (Method.set_fit): _obj-nll fits the
                    labels' NLL in place of the KL to the teacher, _on-val fits on the held-out validation split in
                    place of the train pool, _on-testa on half A of the test set (its teacher the test reference;
                    scored only by the view half:b), _stop-kl stops on the holdout KL in place of the holdout loss
    <b>_<m>[joint|adam]  b cvp or streamlining plus the logit map m, T (point.TempScale) or VS (point.VectorScale):
                    after b's own fit by m's L-BFGS (point.py), jointly with b's scales (joint: CVP through the twin,
                    twin.py; Streamlining by L-BFGS with its scale, point.py), or after b's fit by Adam on the cached
                    moments (adam, twin.py)
    cvp_refit       the paper cvp fit again under its own name (its fit file fit_cvp_refit_seed<N>.pt)
    mc<m>_T, mc<m>_alpha    the MC methods (mc.py)
    h_<study>_at<i>...  a hybrid plan of cvp.pipeline.split at cut site i (hybrid.py; _n<N> its budget methods);
                    h_ledd2mc_...: the L-EDD student's logit Gaussian at learned points (ledd_points.py)
    groups          paper, mc, abl (ABL_GROUP), budget (the adapter's budget_methods at every N of BUDGETS), hybrid
                    (hybrid.names)

resolve(names, ad) expands the groups; an unsupported method raises, and an old name raises with its new name; an
_on-val method raises on a model without a validation split.
"""
import re

from cvp.evaluation import names as NM, reports
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.methods import hybrid, hybrid_cache, ledd_points
from cvp.pipeline.methods.base import FIT_DATA, OBJECTIVES, STOPS, Method
from cvp.pipeline.methods.mc import M_VALUES, DrawGroup, MCMethod
from cvp.pipeline.methods.point import MapMethod, TempScale, VectorScale
from cvp.pipeline.methods.student import StudentMethod
from cvp.pipeline.methods.twin import TwinMethod
from cvp.pipeline.placement import PLACEMENTS, Placement

SUFFIXES = ("k1", "layer", *PLACEMENTS)   # <rules>_<p>: k1 no scales, layer the adapter's cvp_placement, else a
#                                           placement
PAPER_TWINS = {"cvp": ("cvp", "cvp_placement"), "cvp_k1": ("cvp", None), "streamlining": ("streamlining", "logit"),
    "streamlining_k1": ("streamlining", None)}
LOGIT_MAPS = {"T": TempScale, "VS": VectorScale}   # <b>_<m>[joint]: the LogitTransform member of m
RULE_PREFIX = {"sl": "streamlining"}   # a <rules>_<p> prefix that is not its rule set's name
TWIN_LOGIT = ("cvp",)   # <rules>_logit fitted through the twin with only the logit scale trainable, not on the cached
#                         logit moments (cvp_logit is its one "temp" logit method)
PROTOCOL = {   # suffix -> (fit-file tag, cap rule) of the fitted <rules>_<p> methods (twin.py)
    **dict.fromkeys(("layer_offset", "layer_affine", "layer_affstd"), ("_lr0.01", False)),
    **dict.fromkeys(("layer_noattn_offset", "layer_noattn_affine", "layer_noattn_affstd"), ("_lr0.01", False)),
}
DEFAULT_PROTOCOL = ("_rr1113", True)   # lr 0.01, the cap rule
ABLATION = ("act", "norm", "out", "noact", "nonorm", "noout")   # Tab. 1's rule sets beside CVP and Streamlining
ABL_GROUP = (   # Tab. 1 (rule sets), Tab. 9 (placements), Tab. 7 (offsets)
    *(f"{r}_k1" for r in ABLATION), *(f"{r}_logit" for r in (*ABLATION, "cvp")),
    *(f"{r}_layer" for r in ("sl", *ABLATION)), "cvp_block", "cvp_prenl_chan",
    "cvp_layer_offset", "cvp_layer_affine", "cvp_layer_affstd")
GROUPS = {"paper": reports.PAPER_METHODS, "mc": tuple(f"mc{m}_{c}" for m in M_VALUES for c in ("T", "alpha")),
    "abl": ABL_GROUP}
BUDGETS = (100, 300, 1000, 3000)   # the budget group's N (N = 10000 is the paper method)
SETTING = {"obj": {s[5:]: o for o, s in OBJECTIVES.items() if s}, "on": {s[4:]: d for d, s in FIT_DATA.items() if s},
    "stop": {s[6:]: r for r, s in STOPS.items() if s}}
#                    the fit settings' name words: obj-nll -> label_nll, on-val -> val


def budget(ad: ModelAdapter) -> tuple:
    """The budget group of an adapter: its budget_methods (paper names) at every N of BUDGETS; CVP as the twin method of
    its cvp_placement (cvp_layer where that is all_sites, else cvp_<cvp_placement>; the _rr1113 protocol: lr 0.01, the
    cap rule), Streamlining as the paper method (lr 0.01, no cap rule)."""
    cvp = "cvp_layer" if ad.cvp_placement == "all_sites" else f"cvp_{ad.cvp_placement}"
    return tuple(f"{cvp if a == 'cvp' else a}_n{n}" for a in ad.budget_methods for n in BUDGETS)


def method(name: str) -> Method:
    """The method of one name (module docstring): the method of its base name under the fit settings of its suffix."""
    base, obj, on, stop = re.fullmatch(r"(.+?)(?:_obj-([a-z0-9]+))?(?:_on-([a-z0-9]+))?(?:_stop-([a-z]+))?",
        name).groups()
    a = base_method(base)
    if obj is None and on is None and stop is None:
        return a
    if re.fullmatch(r"mc\d+_(T|alpha)", base):
        raise ValueError(f"method {name!r}: an MC method has no fit settings")
    if any(v is not None and v not in SETTING[k] for k, v in (("obj", obj), ("on", on), ("stop", stop))):
        raise ValueError(f"method {name!r}: not in the grammar (fit settings {sorted(SETTING['obj'])} / "
            f"{sorted(SETTING['on'])} / {sorted(SETTING['stop'])})")
    return a.set_fit(SETTING["obj"].get(obj, "kl_teacher"), SETTING["on"].get(on, "train_pool"),
        SETTING["stop"].get(stop, "paper"))


def base_method(name: str) -> Method:
    """The method of a name without fit settings."""
    if mc := re.fullmatch(r"mc(\d+)_(T|alpha)", name):
        return MCMethod(int(mc[1]), mc[2])
    if name.startswith(f"h_{ledd_points.STUDY}_"):
        return ledd_points.LeddPoints(name)
    if name.startswith("h_"):
        return hybrid.HybridMethod(name)
    stem, n = re.fullmatch(r"(.+?)(?:_n(\d+))?", name).groups()
    fit_n = None if n is None else int(n)
    if stem == "map" and fit_n is None:
        return MapMethod()
    if stem == "map_T":
        return TempScale(name, fit_n)
    if stem == "map_VS":
        return VectorScale(name, fit_n)
    if stem in ("bdk", "ledd", "pend2"):
        return StudentMethod(name, stem, fit_n)
    if (t := re.fullmatch(r"(cvp|streamlining)_(T|VS)(joint|adam)?", stem)) and fit_n is None:
        member, (rules, placement) = LOGIT_MAPS[t[2]], PAPER_TWINS[t[1]]
        if t[3] is None or (t[3] == "joint" and t[1] == "streamlining"):   # L-BFGS (point.py)
            joint = t[3] == "joint"   # Streamlining's joint fits start from the sequential fit <b>_<m>
            return member(name, base=base_method(t[1]), joint=joint, warm=f"{t[1]}_{t[2]}" if joint else None)
        return TwinMethod(name, rules, placement, logit_map=member(name), cap_key=t[1],
            after=base_method(t[1]) if t[3] == "adam" else None)
    if stem == "cvp_refit":   # the paper cvp fit again, under its own name and fit file
        return TwinMethod(name, *PAPER_TWINS["cvp"], cap_key="cvp")
    if stem in PAPER_TWINS:
        rules, placement = PAPER_TWINS[stem]
        return twin_method(name, rules, placement, fit_n)
    tw = re.fullmatch(rf"([a-z]+)_({'|'.join(sorted(SUFFIXES, key=len, reverse=True))})", stem)
    if tw is None or tw[1] in RULE_PREFIX.values():
        raise ValueError(f"method {name!r}: not in the grammar (cvp.pipeline.methods; Streamlining's prefix is sl)")
    rules = RULE_PREFIX.get(tw[1], tw[1])
    placement = None if tw[2] == "k1" else "cvp_placement" if tw[2] == "layer" else tw[2]
    if placement == "logit" and rules in TWIN_LOGIT:
        placement = PLACEMENTS["logit"]   # a Placement object: the twin fit (TwinMethod caches only the "logit" string)
    tag, cap_rule = PROTOCOL.get(tw[2], DEFAULT_PROTOCOL)
    return twin_method(name, rules, placement, fit_n, tag, cap_rule)


def twin_method(name: str, rules: str, placement, fit_n: int | None, tag: str | None = None,
        cap_rule: bool = False) -> TwinMethod:
    if placement is None and fit_n is not None:
        raise ValueError(f"method {name!r}: _n<N> on a method without a fit")
    return TwinMethod(name, rules, placement, fit_n, tag if placement is not None else None, cap_rule)


def supported(a: Method, ad: ModelAdapter) -> bool:
    """A twin method needs its rule set among ad.map_sets, its placement's act among ad.scale_acts and, for a tied
    placement, ad.modality_tie."""
    if not isinstance(a, TwinMethod):
        return True
    p = a.placement
    p = None if p in (None, "cvp_placement") else p if isinstance(p, Placement) else PLACEMENTS[p]
    act, tie = ("scale", False) if p is None else (p.act, p.tie)
    return a.rules in ad.map_sets and act in ad.scale_acts and (not tie or ad.modality_tie)


def resolve(names, ad: ModelAdapter) -> list[Method]:
    out = []
    for name in names:
        group = budget(ad) if name == "budget" else hybrid.names(ad) if name == "hybrid" else GROUPS.get(name)
        #       None: a name, not a group
        for n in (name,) if group is None else group:
            if (new := NM.known(n)) not in (None, n):
                raise ValueError(f"method {n!r} is an old name: {new!r}")
            a = method(n)
            if type(a) is hybrid.HybridMethod and ad.head_cache:   # the LLMs: the hybrids on cached head inputs
                a = hybrid_cache.HeadCacheHybrid(n)
            if n.removesuffix(a.suffix()) in reports.PAPER_METHODS and n.removesuffix(a.suffix()) not in ad.methods:
                continue
            if a.fit_data == "val":
                ad.on_val()   # raises on a model without a validation split
            if not supported(a, ad):
                if group is not None:
                    continue
                raise ValueError(f"{ad.model}: no method {n!r} (rule sets {ad.map_sets}, scale acts {ad.scale_acts})")
            if n not in (b.name for b in out):
                out.append(a)
    group = DrawGroup([a for a in out if isinstance(a, MCMethod)])
    for a in group.methods:
        a.group = group
    return out
