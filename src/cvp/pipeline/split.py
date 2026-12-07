"""Split forwards of a converted twin and of its MAP network at cut sites, and hybrid forwards (plans) built on them.

A site is a cut when one value crosses it: every later op reads only that value and constants (the parameters). Then
the twin can run up to the site (its scale included) and from a (mean, variance) pair at the site on, and the MAP
network up to the same value and from an activation on. `Split(twin, net)` finds the cut sites from the twin's
`map_nodes` (cvp.pipeline.convert) and runs both graphs. The twins of convert_hf (ViT-B, VLMs) have no graph:
`HeadSplit(twin, net, drawn)` splits them at the head input and the logits, with a twin in mean_forward_mode as the MAP
network.

A plan (`Plan`) is a list of segments in network order, each a mode ("map": the MAP network at the weight means,
"cvp": the twin, "mc": the MAP network under S weight draws) up to a cut site (the last one up to the logits). Exactly
one of two adjacent segments is cvp; the transition at their site follows from the modes:

    map -> cvp      (activation, variance 0)
    mc -> cvp       the S draws' per-unit mean and unbiased variance (Welford, fp32)
    cvp -> mc/map   S activations a = mu + sigma * eps (eps given per site); cvp -> map with s None: the mean mu only
    map -> mc       the activation a, or with eps given at the site the S points a + eps

- `run_plan`: a plan's logits (a ParamPair, [B, K] for one point, [S, B, K] for draws), or a segment's input.
- `plan_probs`: the mean over the draws of a link of the last segment's logits, for a fit: fixed suffix draws given
    as tensors (draw.batched) run batched in one backward; otherwise its backward runs one draw at a time (a FlatSampler draw writes
    the weights in place). `plan_flops`: the FLOPs of each segment's one pass.
- `mc_moments` (several sites and S in one pass) and `cvp_to_mc`: restart_curve's two hybrids at one site.

    split = Split(twin, net); i = split.sites[3]
    pair = split.twin_at(x, [i])[i]; logits = split.twin_from(i, pair)   # == twin(x)
    logits = run_plan(split, Plan((Segment("cvp", i), Segment("mc")), 16), x, eps={i: eps}, draw=draw)
"""
import contextlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import fx, nn

from cvp.models.cvp.pair import ParamPair
from cvp.pipeline.convert import ConvertedTwin, trace_map
from cvp.pipeline.flops import count


def _depends(g: fx.Graph) -> set[fx.Node]:
    """The nodes whose value depends on the graph's input."""
    dep: set[fx.Node] = set()
    for n in g.nodes:
        if n.op == "placeholder" or any(a in dep for a in n.all_input_nodes):
            dep.add(n)
    return dep


class _Graph:
    """One graph, run from a node's given value and / or up to a node. A node before the start runs only when it does
    not depend on the input (parameters, constants); values are freed after their last use unless kept."""

    def __init__(self, gm: fx.GraphModule):
        self.gm, self.dep = gm, _depends(gm.graph)
        self.order = {n: k for k, n in enumerate(gm.graph.nodes)}
        self.node = {n.name: n for n in gm.graph.nodes}
        self.free: dict[fx.Node, list[fx.Node]] = {}
        last = {}
        for n in gm.graph.nodes:
            for a in n.all_input_nodes:
                last[a] = n
        for a, n in last.items():
            self.free.setdefault(n, []).append(a)

    def is_cut(self, node: fx.Node) -> bool:
        """No input-dependent value other than node's is read after node."""
        k = self.order[node]
        return node in self.dep and all(n is node or self.order[n] > k or all(self.order[u] <= k for u in n.users)
            for n in self.dep)

    def params(self, nodes) -> set[str]:
        """The parameter names that the call_module and get_attr nodes among `nodes` read."""
        out = set()
        for n in nodes:
            if n.op == "call_module":
                out |= {f"{n.target}.{p}" for p, _ in self.gm.get_submodule(n.target).named_parameters()}
            elif n.op == "get_attr":
                out.add(n.target)
        return out

    def run(self, x=None, start: fx.Node | None = None, value=None, keep=(), stop: fx.Node | None = None):
        """(kept values {node: value}, the graph's output or None after `stop`): from the input x, or from `value` as
        the output of node `start`."""
        it = fx.Interpreter(self.gm, garbage_collect_values=False)
        it.env, it.args_iter = {}, iter(() if x is None else (x,))
        on, out = start is None, {}
        for n in self.gm.graph.nodes:
            if n is start:
                it.env[n], on = value, True
            elif on or n not in self.dep:
                if n.op == "output":
                    return out, it.run_node(n)
                it.env[n] = it.run_node(n)
            if n in keep:
                out[n] = it.env[n]
            if n is stop:
                return out, None
            for a in self.free.get(n, ()):
                it.env.pop(a, None)
        raise RuntimeError("the graph has no output node")

    def suffix(self, start: fx.Node) -> fx.GraphModule:
        """The graph from node start's value (its one input) to the output, as its own GraphModule."""
        g, env, on = fx.Graph(), {}, False
        for n in self.gm.graph.nodes:
            if n is start:
                env[n], on = g.placeholder("value"), True
            elif on or n not in self.dep:
                env[n] = g.node_copy(n, env.__getitem__)
        gm = fx.GraphModule(self.gm, g)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return gm

    def prefix(self, stop: fx.Node) -> fx.GraphModule:
        """The graph from its input up to node stop, as its own GraphModule that returns stop's value (compilable)."""
        g, env = fx.Graph(), {}
        for n in self.gm.graph.nodes:
            env[n] = g.node_copy(n, env.__getitem__)
            if n is stop:
                break
        g.output(env[stop])
        gm = fx.GraphModule(self.gm, g)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return gm


class Split:
    """A converted twin and its MAP network, split at their common cut sites.

        sites       the twin's site indices (log_T order) that are cuts of both graphs, in graph order
        twin_at     {site: ParamPair} of the twin up to each site, its scale applied, in one pass
        twin_from   the twin's logit ParamPair from a site's pair on (the scales after the site)
        map_at      {site: activation} of the MAP network in one pass; map_from: its logits from an activation on

    Raises ValueError for a twin without map_nodes, and when a cut's prefix and suffix share a MAP parameter.
    """

    def __init__(self, twin: ConvertedTwin, net: nn.Module):
        if twin.map_nodes is None:
            raise ValueError("the twin has no map_nodes: only twins that cvp.pipeline.convert traced split")
        self.twin, self.net = twin, net
        self.compile, self._prefix = False, {}   # compile: the prefixes from the input under torch.compile (_compiled)
        self._suffix = {}
        self.tg, self.mg = _Graph(twin.net), _Graph(trace_map(net, twin.policy))
        scale = {n.target: n for n in self.tg.gm.graph.nodes if n.op == "call_module"}
        self.tnode, self.mnode = {}, {}
        for i, name in enumerate(twin.map_nodes):
            if name is None:
                continue
            t, m = scale[f"scales.{i}"], self.mg.node[name]
            if self.tg.is_cut(t) and self.mg.is_cut(m):
                self.tnode[i], self.mnode[i] = t, m
        self.sites = sorted(self.tnode, key=lambda i: self.tg.order[self.tnode[i]])
        nodes = list(self.mg.gm.graph.nodes)
        for i in self.sites:
            k = self.mg.order[self.mnode[i]]
            shared = self.mg.params(nodes[:k + 1]) & self.mg.params(nodes[k + 1:])
            if shared:
                raise ValueError(f"site {twin.sites()[i].name}: prefix and suffix share {sorted(shared)[:3]}")

    def name(self, i: int) -> str:
        return self.twin.sites()[i].name

    def scale_sites(self, start: int | None, until: int | None) -> list[int]:
        """The twin site indices whose scales run after site start's (None: from the input) up to and including site
        until's (None: to the logits)."""
        lo = -1 if start is None else self.tg.order[self.tnode[start]]
        hi = len(self.tg.order) if until is None else self.tg.order[self.tnode[until]]
        return sorted(int(n.target.split(".")[1]) for n in self.tg.gm.graph.nodes if n.op == "call_module"
            and n.target.startswith("scales.") and lo < self.tg.order[n] <= hi)

    def suffix_params(self, i: int) -> set[str]:
        """The MAP parameter names that the network reads after site i."""
        return self.mg.params(list(self.mg.gm.graph.nodes)[self.mg.order[self.mnode[i]] + 1:])

    def twin_at(self, x, idx) -> dict[int, ParamPair]:
        nodes = {self.tnode[i]: i for i in idx}
        kept, _ = self.tg.run(x, keep=nodes, stop=max(nodes, key=self.tg.order.get))
        return {nodes[n]: v for n, v in kept.items()}

    def twin_from(self, i: int, pair: ParamPair) -> ParamPair:
        return self.tg.run(start=self.tnode[i], value=pair)[1]

    def map_at(self, x, idx) -> dict[int, torch.Tensor]:
        nodes = {self.mnode[i]: i for i in idx}
        kept, _ = self.mg.run(x, keep=nodes, stop=max(nodes, key=self.mg.order.get))
        return {nodes[n]: v for n, v in kept.items()}

    def map_from(self, i: int, a: torch.Tensor) -> torch.Tensor:
        return self.mg.run(start=self.mnode[i], value=a)[1]

    def twin_run(self, start: int | None, value, until: int | None):
        """The twin from site start's pair (None: from the input value) up to site until (its scale applied; None:
        the logit pair); compiled from the input to a site when self.compile."""
        if self.compile and start is None and until is not None:
            return self._compiled("twin", until)(value)
        return _span(self.tg, self.tnode, start, value, until)

    def map_run(self, start: int | None, value, until: int | None) -> torch.Tensor:
        """The MAP network from site start's activation (None: from the input value) up to site until (None: the
        logits); compiled from the input to a site when self.compile."""
        if self.compile and start is None and until is not None:
            return self._compiled("map", until)(value)
        return _span(self.mg, self.mnode, start, value, until)

    def map_suffix(self, i: int) -> fx.GraphModule:
        """The MAP graph from site i's activation to the logits as a GraphModule (cached; for functional calls)."""
        if i not in self._suffix:
            self._suffix[i] = self.mg.suffix(self.mnode[i])
        return self._suffix[i]

    def _compiled(self, which: str, until: int):
        """The prefix of the twin or MAP graph up to site until under torch.compile (mode reduce-overhead), once per
        site; each call marks a new CUDA-graph step, so a prefix output lives until the next prefix call."""
        if (which, until) not in self._prefix:
            g, node = (self.tg, self.tnode) if which == "twin" else (self.mg, self.mnode)
            self._prefix[(which, until)] = torch.compile(g.prefix(node[until]), mode="reduce-overhead")
        fn = self._prefix[(which, until)]

        def call(x):
            torch.compiler.cudagraph_mark_step_begin()
            return fn(x)
        return call


@contextlib.contextmanager
def mean_mode():
    """Every moment-map layer runs its plain forward on the parameter means (cvp_config.mean_forward_mode) inside."""
    from cvp.models.cvp.config import config
    old, config.mean_forward_mode = config.mean_forward_mode, True
    try:
        yield
    finally:
        config.mean_forward_mode = old


class _MeanHead(nn.Module):
    """A convert_hf twin net's head in mean_forward_mode: activation [..., D] -> logits."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        with mean_mode():
            return self.net.head(ParamPair.from_mean(a)).mean


class HeadSplit:
    """A convert_hf twin (no map_nodes) and its MAP network `net`, a twin of the same model run in mean_forward_mode
    (the VLMs' MAP network, adapters.spec.MeanNet), split at two sites: the head input (the twin net's FEATURES site;
    its features() returns the head input pair) and the logits (pre_logit). The head is the net's classifier; `drawn`
    names the MAP parameters a weight draw writes. Split's interface for the plans (sites, name, scale_sites,
    suffix_params, twin_at, twin_run, map_at, map_run, map_suffix); never compiled."""

    compile = False

    def __init__(self, twin: ConvertedTwin, net: ConvertedTwin, drawn: set[str]):
        self.twin, self.net = twin, net
        names = [s.name for s in twin.sites()]
        self.feat, self.logit = names.index(twin.net.FEATURES), names.index("pre_logit")
        self.sites = [self.feat, self.logit]
        self.head_scales = sorted(names.index(n) for n in twin.net.HEAD_SLOTS)
        self._head, self._id = _MeanHead(net.net), nn.Identity()
        self.head_params = {n for n, _ in self._head.named_parameters() if n.startswith("net.classifier.")
            and n in drawn}

    def name(self, i: int) -> str:
        return self.twin.sites()[i].name

    def scale_sites(self, start: int | None, until: int | None) -> list[int]:
        every = range(len(self.twin.sites()))
        if start is None:
            return [j for j in every if j not in self.head_scales] if until == self.feat else list(every)
        return list(self.head_scales) if start == self.feat else []

    def suffix_params(self, i: int) -> set[str]:
        return set(self.head_params) if i == self.feat else set()

    def map_suffix(self, i: int) -> nn.Module:
        return self._head if i == self.feat else self._id

    def twin_run(self, start: int | None, value, until: int | None):
        if start is None:
            return self.twin.net.features(value) if until == self.feat else self.twin(value)
        return self.twin.net.head(value) if start == self.feat else value

    def map_run(self, start: int | None, value, until: int | None) -> torch.Tensor:
        if start is not None:
            return self._head(value) if start == self.feat else value
        with mean_mode(), torch.no_grad():   # no MAP prefix trains; a checkpointed layer would recompute in eager mode
            return (self.net.net.features(value) if until == self.feat else self.net(value)).mean

    def twin_at(self, x, idx) -> dict[int, ParamPair]:
        return {i: self.twin_run(None, x, i) for i in idx}

    def map_at(self, x, idx) -> dict[int, torch.Tensor]:
        return {i: self.map_run(None, x, i) for i in idx}


def _span(g: _Graph, node: dict, start, value, until):
    args = {"x": value} if start is None else {"start": node[start], "value": value}
    if until is None:
        return g.run(**args)[1]
    kept, _ = g.run(**args, keep={node[until]}, stop=node[until])
    return kept[node[until]]


class _Welford:
    """Running float32 mean and M2 of a stream of tensors; pair(): (mean, M2 / (k - 1)), variance 0 at k = 1."""

    def __init__(self):
        self.k, self.mean, self.m2 = 0, None, None

    def add(self, v: torch.Tensor) -> None:
        v = v.float()
        if self.mean is None:
            self.mean, self.m2 = torch.zeros_like(v), torch.zeros_like(v)
        self.k += 1
        d = v - self.mean
        self.mean += d / self.k
        self.m2 += d * (v - self.mean)

    def pair(self) -> ParamPair:
        return ParamPair(self.mean.clone(), self.m2 / max(self.k - 1, 1))


def mc_moments(split: Split, x, idx, s_values, draw: Callable[[int], contextlib.AbstractContextManager]
        ) -> dict[int, dict[int, ParamPair]]:
    """{S: {site: ParamPair(mean, variance)}} of the MAP activations at the sites over the first S of max(s_values)
    weight draws (draw(k): the context of draw k), one pass; float32 Welford, variance M2 / (S - 1) (0 at S = 1)."""
    acc = {i: _Welford() for i in idx}
    out = {}
    for k in range(max(s_values)):
        with draw(k):
            for i, v in split.map_at(x, idx).items():
                acc[i].add(v)
        if k + 1 in s_values:
            out[k + 1] = {i: acc[i].pair() for i in idx}
    return out


MODES = ("map", "cvp", "mc")


@dataclass(frozen=True)
class Segment:
    """One segment of a plan: mode "map" / "cvp" / "mc" up to the cut site `until` (None: up to the logits)."""
    mode: str
    until: int | None = None


@dataclass(frozen=True)
class Plan:
    """Segments in network order and s, the draw count: of every mc segment and of a map segment after a cvp one (s
    None: that map segment runs on the mean). cvp_scales(split): the twin sites whose scales the plan applies."""
    segments: tuple[Segment, ...]
    s: int | None = None

    def __post_init__(self):
        seg = self.segments
        if not seg or seg[-1].until is not None or any(g.until is None for g in seg[:-1]):
            raise ValueError(f"{self}: every segment but the last ends at a site, the last at the logits")
        if any(g.mode not in MODES for g in seg):
            raise ValueError(f"{self}: modes are {MODES}")
        if any((a.mode == "cvp") == (b.mode == "cvp") and (a.mode, b.mode) != ("map", "mc")
                for a, b in itertools.pairwise(seg)):
            raise ValueError(f"{self}: of two adjacent segments exactly one is cvp, or they are map -> mc")
        if any(g.mode == "mc" for g in seg) and self.s is None:
            raise ValueError(f"{self}: an mc segment needs s")

    def start(self, k: int) -> int | None:
        """The site segment k starts at (None: the input)."""
        return None if k == 0 else self.segments[k - 1].until

    def sampled(self, k: int) -> bool:
        """Segment k runs s times: an mc segment, or a map segment after a cvp one when s is given."""
        g = self.segments[k]
        return g.mode == "mc" or (g.mode == "map" and k > 0 and self.s is not None)

    def cvp_scales(self, split: Split) -> list[int]:
        return sorted(j for k, g in enumerate(self.segments) if g.mode == "cvp"
            for j in split.scale_sites(self.start(k), g.until))


PLANS = {   # the hybrid studies at site i with s draws (experiments/hybrid)
    "mc_to_cvp": lambda i, s: Plan((Segment("mc", i), Segment("cvp")), s),
    "map_to_cvp": lambda i, s: Plan((Segment("map", i), Segment("cvp"))),
    "cvp_to_mc": lambda i, s: Plan((Segment("cvp", i), Segment("mc")), s),
    "cvp_to_map_mean": lambda i, s: Plan((Segment("cvp", i), Segment("map"))),
    "cvp_to_map_sampled": lambda i, s: Plan((Segment("cvp", i), Segment("map")), s),
    "sl_to_mc": lambda i, s: Plan((Segment("cvp", i), Segment("mc")), s),   # cvp_to_mc's plan; its twin: Streamlining's
    "map_to_mc": lambda i, s: Plan((Segment("map", i), Segment("mc")), s),
    "map_to_cvp_to_mc": lambda i, s, j: Plan((Segment("map", i), Segment("cvp", j), Segment("mc")), s),   # MAP up to
    #                                     i, CVP from i to j, the S points through the MAP suffix after j
}


class _Draws(NamedTuple):
    """A non-cvp segment's output, lazily: n draws (None: one value) of fn(k, *ts) under the context enter(k); every:
    all n draws stacked from *ts in one batched call (fixed draws whose weights are tensors: draw.batched), or None."""
    n: int | None
    ts: tuple
    fn: Callable
    enter: Callable
    every: Callable | None = None


def _no_draw(k):
    return contextlib.nullcontext()


def _segment(split: Split, plan: Plan, k: int, inp, eps: dict, draw) -> ParamPair | _Draws:
    """Segment k's output from its input: a ParamPair for cvp, else _Draws."""
    g, start = plan.segments[k], plan.start(k)
    if g.mode == "cvp":
        return split.twin_run(start, inp, g.until)
    run = lambda v: split.map_run(start, v, g.until)
    enter = draw if g.mode == "mc" else _no_draw
    batched = g.mode == "mc" and g.until is None and hasattr(draw, "batched")   # fixed suffix draws as tensors
    if not isinstance(inp, ParamPair) and g.mode == "mc" and start in eps:   # map -> mc: the points a + eps
        e = eps[start]
        if e.dim() == inp.dim():
            e = e[:, None]
        return _Draws(len(e), (inp, e), lambda j, a, ee: run(a + ee[j]), enter,
            (lambda a, ee: draw.batched(a[None] + ee)) if batched else None)
    if not isinstance(inp, ParamPair):   # the input, or an activation: the MAP network on it (mc: under each draw)
        return _Draws(plan.s if g.mode == "mc" else None, (inp,), lambda j, a: run(a), enter)
    if not plan.sampled(k):
        return _Draws(None, (inp.mean,), lambda j, m: run(m), enter)
    if start not in eps:
        raise KeyError(f"plan {plan}: no eps points at site {start}")
    e = eps[start]
    if e.dim() == inp.mean.dim():
        e = e[:, None]
    pos = inp.var > 0   # sigma 0 where the variance is not positive, with a zero gradient there (sqrt'(0) is inf)
    std = torch.where(pos, inp.var, 1).sqrt() * pos
    return _Draws(len(e), (inp.mean, std, e), lambda j, m, sd, ee: run(m + sd * ee[j]), enter,
        (lambda m, sd, ee: draw.batched(m[None] + sd[None] * ee)) if batched else None)


def _value(d: _Draws) -> torch.Tensor:
    if d.n is None:
        return d.fn(None, *d.ts)
    if d.every is not None:
        return d.every(*d.ts)
    out = []
    for j in range(d.n):
        with d.enter(j):
            out.append(d.fn(j, *d.ts))
    return torch.stack(out)


def _cvp_input(d: _Draws) -> ParamPair:
    """A cvp segment's input from the non-cvp segment before it: (activation, 0) or the draws' Welford moments."""
    if d.n is None:
        a = d.fn(None, *d.ts)
        return ParamPair(a, torch.zeros_like(a))
    acc = _Welford()
    for j in range(d.n):
        with d.enter(j):
            acc.add(d.fn(j, *d.ts))
    return acc.pair()


def run_plan(split: Split, plan: Plan, x=None, eps: dict | None = None, draw=None, start: int = 0, value=None,
        stop: int | None = None):
    """The plan's logits for the input batch x: a ParamPair (last segment cvp), [B, K] (one point) or [S, B, K]. eps
    {site: [n, *units] or [n, B, *units]}: the points of each cvp -> sampled transition (n draws: plan.s or a chunk of
    them); draw(k): the weight context of draw k of the mc segments (keyed draws give the same weights at every
    entry). start, value: from segment start's input value; stop: return segment stop's input instead."""
    eps, draw = eps or {}, draw or _no_draw
    inp = x if start == 0 else value
    for k in range(start, len(plan.segments) if stop is None else stop):
        out = _segment(split, plan, k, inp, eps, draw)
        if k + 1 < len(plan.segments):
            inp = _cvp_input(out) if plan.segments[k + 1].mode == "cvp" else out if isinstance(out, ParamPair) \
                else _value(out)   # map -> mc: the activation
    if stop is not None:
        return inp
    return out if isinstance(out, ParamPair) else _value(out)


class _DrawMean(torch.autograd.Function):
    """The mean over draws k of fn(k, *ts) under enter(k). Backward runs each draw again under its context and
    back-propagates it there: a FlatSampler draw writes the weights in place, so a graph kept across draws would read
    the restored means in backward. Memory: one draw's graph at a time."""

    @staticmethod
    def forward(ctx, fn, enter, n, *ts):
        ctx.save_for_backward(*ts)
        ctx.fn, ctx.enter, ctx.n = fn, enter, n
        out = 0
        for j in range(n):
            with enter(j):
                out = out + fn(j, *ts)
        return out / n

    @staticmethod
    def backward(ctx, g):
        need = ctx.needs_input_grad[3:]
        ts = [t.detach().requires_grad_(r) for t, r in zip(ctx.saved_tensors, need)]
        with torch.enable_grad():
            for j in range(ctx.n):
                with ctx.enter(j):
                    torch.autograd.backward(ctx.fn(j, *ts), g / ctx.n)
        return None, None, None, *(t.grad if r else None for t, r in zip(ts, need))


def plan_probs(split: Split, plan: Plan, x, link: Callable[[torch.Tensor], torch.Tensor], eps: dict | None = None,
        draw=None, start: int = 0, value=None) -> torch.Tensor:
    """[B, K] link of the logits of a plan that ends in a map or mc segment, averaged over its draws; differentiable in
    the cvp scales and eps (one draw's graph at a time); start, value as in run_plan (the last segment's input value:
    a cached prefix). Raises ValueError for a plan that ends in cvp (read its pair out instead). Gradients do not pass
    through an earlier mc segment."""
    k = len(plan.segments) - 1
    if plan.segments[k].mode == "cvp":
        raise ValueError(f"plan {plan} ends in cvp: read out its logit pair")
    inp = run_plan(split, plan, x, eps, draw, start=start, value=value, stop=k)
    d = _segment(split, plan, k, inp, eps or {}, draw or _no_draw)
    if d.n is None:
        return link(d.fn(None, *d.ts))
    if d.every is not None:   # all draws in one batched call, one backward
        return link(d.every(*d.ts)).mean(0)
    return _DrawMean.apply(lambda j, *ts: link(d.fn(j, *ts)), d.enter, d.n, *d.ts)


def plan_flops(split: Split, plan: Plan, x1) -> list[int]:
    """The FLOPs (flops.count) of one pass of each segment on the one-input batch x1 at the weight means, a sampled
    segment's transition into it (mean + std x eps) included. A sampled segment costs plan.s of them."""
    out, eps = [], {}
    with torch.no_grad():
        inp = x1
        for k in range(len(plan.segments)):
            if plan.sampled(k) and isinstance(inp, ParamPair):
                eps[plan.start(k)] = torch.zeros(1, *inp.mean.shape[1:], device=inp.mean.device)
            def seg(k=k, inp=inp):
                d = _segment(split, plan, k, inp, eps, _no_draw)
                return d if isinstance(d, ParamPair) else d.fn(0 if d.n else None, *d.ts)
            f, val = count(seg)
            out.append(f)
            if k + 1 < len(plan.segments):
                inp = ParamPair(val, torch.zeros_like(val)) if plan.segments[k + 1].mode == "cvp" else val
    return out


def cvp_to_mc(split: Split, i: int, pair: ParamPair, eps: torch.Tensor,
        draw: Callable[[int], contextlib.AbstractContextManager] = _no_draw) -> torch.Tensor:
    """[S, B, ...] MAP suffix logits at activations a = mean + sqrt(var) * eps of the site-i pair [B, *units]: eps
    [S, *units] (one set of S points for every input) or [S, B, *units]; draw s's suffix weights under draw(s) (default:
    the weight means). Differentiable in the pair and eps only without weight noise (a fit under draws: plan_probs)."""
    plan = Plan((Segment("cvp", i), Segment("mc")), len(eps))
    return run_plan(split, plan, eps={i: eps}, draw=draw, start=1, value=pair)
