"""Hybrid methods: a plan of cvp.pipeline.split (MAP / MC / CVP segments around a cut site) as a pipeline method.

    h_<study>_at<i>[_to<j>][_S<s>][_<noise><set>][_frozen][_elr<x>][_acc<k>][_n<N>][_paper]
        study   a split.PLANS study: mc2cvp (an MC prefix, then CVP), map2cvp, cvp2mc, cvp2map (the MAP suffix on the
                mean activation), cvp2maps (S activation draws through the MAP suffix at the weight means),
                map2cvp2mc (MAP up to i, CVP from i to j, learned points at j: c<j> only, never frozen)
        at<i>   the cut site, twin site index i; to<j> map2cvp2mc's points site; S<s> the draws (mc2cvp, cvp2mc,
                cvp2maps)
        noise   cvp2mc: a (eps and weights fresh per fit step), b<j> (fixed set j: S eps points shared by all inputs and
                S weight draws, in the fit and at test) or c<j> (b<j> with the eps points trainable); cvp2maps: a;
                sl2mc (Streamlining's twin, kappa = 1 at the start) and map2mc (the MAP prefix, points a + eps): c<j>
        _frozen c<j> with the prefix frozen: its suffix input cached per pool row, only the eps points fitted
        _elr<x> c<j> with the eps points' lr x in place of EPS_LR (the scales keep LR)
        _acc<k> a fit with k times the adapter's gradient accumulation (k times its effective batch)
        _n<N>   a budget method: the fit on a nested subset of N rows (base.budget_split), its caps x pool / N
        _paper  no fit: the paper CVP fit's scales

The fit is the paper CVP fit's (TwinMethod: the KL to the train teacher, lr 0.01, holdout early stopping) from its
scales, with the scales of the plan's cvp segment that the placement trains (the twin's _mask) trainable; c<j> also
fits the eps points at the fixed lr EPS_LR
(map2mc's in units of the per-unit MC std). A plan that ends in cvp fits on its suffix input cached per pool row; a sampled suffix back-propagates one draw at a time (split.plan_probs). The test
draws of a and of mc2cvp are restart_curve's (HYBRID_STREAM per test batch, eps by test row). cost: the plan's MAP
passes (split.plan_flops). names(ad) is the group "hybrid": every name at every BLOCK_STRIDE-th block output.
The fixed weight draws of b / c are FlatSampler's, the suffix's parameters cached once (SuffixDraws). map2mc's points
start at U(-sqrt 3, sqrt 3) times the per-unit MC std at the site (INIT_DRAWS weight draws per fit row). The convert_hf
twins (ViT-B/16, the VLMs) split at the head input and the logits (split.HeadSplit; MAP network and draws: a twin in
mean_forward_mode). A fixed set's test predictive is reduced per test batch (mean, MI, the energy distance of its S
atoms: Context.ed_points), so no [N, S, K] array is held.
"""
import contextlib
import math
import re
from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from cvp.evaluation import heads, names as NM
from cvp.models.cvp.config import MapSet
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import fitting as FIT
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.config import (
    HYBRID_FIT_STREAM,
    HYBRID_FIXED_STREAM,
    HYBRID_HOLD_STREAM,
    HYBRID_POOL_STREAM,
    HYBRID_STREAM,
    SEED_STRIDE,
    batch_seed,
)
from cvp.pipeline.methods.base import Output, fit_target, load_fit
from cvp.pipeline.methods.twin import LR, TwinMethod, fit_loss, predictive
from cvp.pipeline.split import PLANS, HeadSplit, Plan, Segment, Split, mc_moments, plan_flops, plan_probs, run_plan
from cvp.sampling import counter_rng, variances_from_var_params
from cvp.sampling.counter_rng import STREAMS, CounterStream, rows_normal

STUDIES = {"mc2cvp": "mc_to_cvp", "map2cvp": "map_to_cvp", "cvp2mc": "cvp_to_mc", "cvp2map": "cvp_to_map_mean",
    "cvp2maps": "cvp_to_map_sampled", "sl2mc": "sl_to_mc", "map2mc": "map_to_mc", "map2cvp2mc": "map_to_cvp_to_mc"}
#                                     name word -> split.PLANS study
POINTS = ("cvp_to_mc", "sl_to_mc", "map_to_mc", "map_to_cvp_to_mc")   # the learned-point studies (c<j>)
INIT_DRAWS = 16                 # map2mc: MC weight draws per fit row for the per-unit std of its points' start
S_VALUES = (4, 16, 64)          # the group's draws
FIXED_SETS = 3                  # the group's fixed sets of b and c
EPS_LR = 0.1                    # c: the eps points' lr (no grid; the scales keep LR)
BLOCK_STRIDE = 2                # the group's sites: every BLOCK_STRIDE-th block output, counted back from the last
BLOCK_OUT = r"stacks\.\d+:sum|post_ffn\.\d+"   # a block output: a ResNet block's sum, a ViT block's FFN output
DRAWS_PER_ROW = 256             # test eps by row: restart_curve's largest S, so its rows' eps are these
EPS_CHUNK = 16                  # test draws per pass through the suffix (memory only)
COMPILE = False                 # True: on CUDA the twin and MAP prefixes from the input under torch.compile
#                                 (Split.compile); off until the Streamlining twin matches eager (compile_check)
ONE_BATCH = True                # the twin fit's fit_batch x accum micro-batches as one batch (the same optimizer steps,
#                                 fewer and larger passes) / False: the twin fit's micro-batches
MICRO_BATCH = ("tinyimagenet_preresnet110_ivon", "tinyimagenet_densenet121_ivon", "cifar100_vits4_ivon",
    "imagenet_resnet50_ivon", "cifar100_vitb16_ivon", "vqav2_vilt_ivon", "vqav2_beit3_ivon", "nlvr2_beit3_ivon",
    "cifar100_vitb16_laplace", *(f"{d}_vitb16_ivon" for d in ("dtd", "resisc45", "isic2019", "eyepacs")),
    "dtd_vitb16_last2_ivon", "resisc45_vitb16_last2_ivon", "obqa_llama2_lora_ivon", "arcc_llama2_lora_ivon",
    "obqa_llama2_lora_blob", "arcc_llama2_lora_blob")
#                                 models whose twin does not fit one batch of fit_batch x accum in 80 GB: micro-batches
BATCH_BYTES = 2 ** 33            # SuffixDraws: the stacked suffix parameter bytes of one batched call (larger S: chunks)
FIXED_STRIDE = 1000             # fixed set j's weight draw k: key j * FIXED_STRIDE + k on HYBRID_FIXED_STREAM
NAME = NM.HYBRID   # the key grammar


def ce(head: str, q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The fit loss of a predictive q to the teacher: FIT.teacher_ce, the sigmoid head's per-answer BCE."""
    return heads.teacher_ce(head, q, target) if head == "sigmoid" else FIT.teacher_ce(q, target)


def finite(*ts: torch.Tensor) -> None:
    """Raises FloatingPointError when a fit's output holds a non-finite value (teacher_ce would floor its log at -100
    and hide it)."""
    if not all(torch.isfinite(t).all() for t in ts):
        raise FloatingPointError("the hybrid's output holds a non-finite value: the fitted parameters diverged")


def key(stream: int, idx: int) -> int:
    """batch_seed(stream, idx); raises when idx would reach the next stream's keys."""
    if not 0 <= idx < SEED_STRIDE:
        raise ValueError(f"noise key {idx} of stream {stream} out of range")
    return batch_seed(stream, idx)


def keyed(sampler, key_of):
    """draw(k): the context of the sampler's first draw at key_of(k), the same weights at every entry."""
    def draw(k: int):
        sampler.seed(key_of(k))
        return sampler.draw()
    return draw


def fixed_set(sampler, j: int, s: int, units, dev) -> tuple[torch.Tensor, object]:
    """(eps points [s, *units], draw) of fixed set j: points on counter stream hybrid_points, draw k the weight draw of
    key j * FIXED_STRIDE + k (a smaller s takes the first points and draws). Set 0 takes any s: its draws from
    FIXED_STRIDE on are set 1's first draws."""
    if j > 0 and s >= FIXED_STRIDE:
        raise ValueError(f"S {s} >= FIXED_STRIDE {FIXED_STRIDE}")
    eps = counter_rng.normal((s, *units), key(HYBRID_FIXED_STREAM, j), stream=STREAMS["hybrid_points"], device=dev)
    return eps, keyed(sampler, lambda k: key(HYBRID_FIXED_STREAM, j * FIXED_STRIDE + k))


def test_draws(ad, split: Split, plan: Plan, sampler, seed: int, i: int, pair, b: int, row0: int, link,
        per_row: int = DRAWS_PER_ROW) -> torch.Tensor:
    """[B, plan.s, K] per-draw probabilities of a cvp -> sampled plan on test batch b (rows row0..) from the site-i pair:
    the weight draws of the batch (HYBRID_STREAM; unused by a map suffix), eps by test row (per_row draws per row)."""
    sampler.seed(batch_seed(HYBRID_STREAM, b))
    draw = lambda k: sampler.draw()
    pd = torch.empty(len(pair.mean), plan.s, ad.n_classes, device=pair.mean.device)
    for k in range(0, plan.s, EPS_CHUNK):
        n = min(EPS_CHUNK, plan.s - k)
        eps = rows_normal(row0, len(pair.mean), k, n, pair.mean[0].numel(), per_row, seed * SEED_STRIDE + i,
            stream=STREAMS["hybrid"], device=pair.mean.device).view(n, *pair.mean.shape)
        pd[:, k:k + n] = link(run_plan(split, plan, eps={i: eps}, draw=draw, start=1, value=pair)).transpose(0, 1)
    return pd


def block_outputs(split: Split, stride: int = BLOCK_STRIDE) -> list[int]:
    """Every stride-th block output among the cut sites (BLOCK_OUT), counted back from the last, in graph order."""
    blocks = [i for i in split.sites if re.fullmatch(BLOCK_OUT, split.name(i))]
    if not blocks:
        raise ValueError(f"no block output among the cut sites {[split.name(i) for i in split.sites]}")
    keep = set(blocks[::-1][::stride])
    return [i for i in blocks if i in keep]


_FROZEN: dict = {}   # the last frozen prefix cache: (model, seed, device, study, site, rows) -> (mean, var, rows, unit
#                      std)


class SuffixDraws:
    """draw(k) for k < s: FlatSampler's keyed draw k on the parameters the MAP suffix (split.map_suffix: the graph after
    the site, or HeadSplit's head) reads, their values stacked once [s, ...] and copied in under the context (the means
    restored after): the same weights as the full draw where the suffix reads them. batched(a): the suffix logits
    [s, B, K] of the activations a [s, B, *units], draw k on a[k], by a vmap of a functional call over chunks of draws
    whose stacked parameters fit in BATCH_BYTES (one chunk unless s x the suffix's parameter bytes exceed it)."""

    def __init__(self, split: Split | HeadSplit, site: int, draw, s: int):
        self.module = split.map_suffix(site)
        named = dict(self.module.named_parameters())
        self.names = [n for n in sorted(split.suffix_params(site)) if n in named]
        self.params = [named[n] for n in self.names]
        with torch.no_grad():
            self.means = [q.detach().clone() for q in self.params]
            self.stacked = {n: q.new_empty((s, *q.shape)) for n, q in zip(self.names, self.params)}
            for k in range(s):
                with draw(k):
                    for n, q in zip(self.names, self.params):
                        self.stacked[n][k].copy_(q)
        per = sum(q.numel() * q.element_size() for q in self.params)
        self.chunk = s if per * s <= BATCH_BYTES else max(1, BATCH_BYTES // per)
        if self.chunk < s:
            print(f"  SuffixDraws: S {s} x {per / 2 ** 20:.0f} MiB of suffix parameters > BATCH_BYTES: batched calls of "
                f"{self.chunk} draws", flush=True)

    def batched(self, a: torch.Tensor) -> torch.Tensor:
        f = torch.func.vmap(lambda p, x: torch.func.functional_call(self.module, p, (x,)))
        return torch.cat([f({n: t[k:k + self.chunk] for n, t in self.stacked.items()}, a[k:k + self.chunk])
            for k in range(0, len(a), self.chunk)])

    @contextlib.contextmanager
    def __call__(self, k: int):
        with torch.no_grad():
            for n, q in zip(self.names, self.params):
                q.copy_(self.stacked[n][k])
        try:
            yield
        finally:
            with torch.no_grad():
                for q, v in zip(self.params, self.means):
                    q.copy_(v)


class Hybrid(nn.Module):
    """The twin (as .model, so calibrate prints its scales) and a fixed set's eps points: a buffer, or trainable as
    eps = unit * mult * raw (Adam moves eps by unit x mult x the scales' lr; points given in units of `unit`, 1 when
    None); draw: the set's weight draws."""

    def __init__(self, twin, points: torch.Tensor | None = None, mult: float | None = None, draw=None,
            unit: torch.Tensor | None = None):
        super().__init__()
        self.model, self.mult, self.draw, self.unit = twin, mult, draw, 1 if unit is None else unit
        if points is not None and mult is not None:
            self.raw = nn.Parameter(points / mult)
        elif points is not None:
            self.register_buffer("fixed", points)

    @property
    def points(self) -> torch.Tensor:
        return self.raw * self.mult * self.unit if self.mult is not None else self.fixed


@dataclass
class Parts:
    """The paper CVP twin (scales of the paper fit), its Split with the MAP network, the sampler, the paper scales."""
    twin: object
    split: Split | HeadSplit
    sampler: object
    paper: dict


class HybridMethod(TwinMethod):
    """A plan as a method (module docstring); fit through grid_fit and calibrate like a TwinMethod."""
    streams = MappingProxyType({"fit": STREAMS["fit"], "hybrid": STREAMS["hybrid"], "hybrid_fit": STREAMS["hybrid_fit"],
        "hybrid_points": STREAMS["hybrid_points"]})

    def __init__(self, name: str):
        m = NAME.fullmatch(name)
        if m is None:
            raise ValueError(f"method {name!r}: not in the hybrid grammar (cvp.pipeline.methods.hybrid)")
        self.study, self.site = STUDIES[m["study"]], int(m["site"])
        self.to = None if m["to"] is None else int(m["to"])
        self.pt = self.site if self.to is None else self.to   # the site of the points (and of a's eps)
        self.s = None if m["s"] is None else int(m["s"])
        self.noise, self.fixed = m["noise"], None if not m["set"] else int(m["set"])
        self.frozen = m["frozen"] is not None
        self.eps_lr = EPS_LR if m["elr"] is None else float(m["elr"])
        self.acc = None if m["acc"] is None else int(m["acc"])
        fit_n = None if m["n"] is None else int(m["n"])
        sampled = self.study in ("mc_to_cvp", "cvp_to_mc", "cvp_to_map_sampled", "sl_to_mc", "map_to_mc",
            "map_to_cvp_to_mc")
        noise_ok = {"cvp_to_mc": ("a", "b", "c"), "cvp_to_map_sampled": ("a",), "sl_to_mc": ("c",),
            "map_to_mc": ("c",), "map_to_cvp_to_mc": ("c",)}.get(self.study, (None,))
        if (self.s is not None) != sampled or self.noise not in noise_ok or (self.fixed is None) != (self.noise in
                (None, "a")) or (m["paper"] and self.noise == "c") or (self.frozen and self.noise != "c") or (
                self.study == "map_to_mc" and not self.frozen) or (self.to is not None) != (
                self.study == "map_to_cvp_to_mc") or (self.to is not None and self.frozen) or (
                m["elr"] is not None and self.noise != "c") or (m["paper"] and self.acc is not None) or self.acc == 0 or (
                m["paper"] and fit_n is not None):
            raise ValueError(f"method {name!r}: S, noise, set, _frozen, _elr, _acc and _n do not fit the study "
                f"{self.study}")
        self.rules_name = "streamlining" if self.study == "sl_to_mc" else "cvp"
        super().__init__(name, self.rules_name, None if m["paper"] else "cvp_placement", fit_n)
        self.cost_key = "cvp"
        self.lr = self.eps_lr if self.noise == "c" else LR
        self.settings = dict(self.settings) | {"plan": self.study, "site": self.site, "to": self.to, "s": self.s,
            "noise": self.noise,
            "fixed_set": self.fixed, "eps_lr": self.lr if self.noise == "c" else None, "frozen": self.frozen} | (
            {} if self.acc is None else {"accum_mult": self.acc})
        self._parts, self._unit_std = None, None

    def plan(self) -> Plan:
        return PLANS[self.study](self.site, self.s, *(() if self.to is None else (self.to,)))

    def knobs(self, ad: ModelAdapter) -> dict:
        k = super().knobs(ad)
        k = k if self.acc is None else k | {"accum": k["accum"] * self.acc}
        return k | {"batch": k["batch"] * k["accum"], "accum": 1} if ONE_BATCH and ad.model not in MICRO_BATCH else k

    def scales_name(self, ad: ModelAdapter) -> str:
        return f"{self.study} at site {self.site}: its cvp segment"

    def parts(self, ad: ModelAdapter, seed: int, dev) -> Parts:
        """The prefix twin with its own maps attached (MapSet): the paper CVP fit's (cvp2mc, map2mc: map2mc runs no
        twin, its Split needs one), or Streamlining's at kappa = 1 (sl2mc); its Split, the sampler, its start state.
        A convert_hf twin: its HeadSplit with a twin under the cvp rules as the MAP network, sampled by
        ad.twin_sampler (FlatSampler; the Laplace model's KFAC draws)."""
        if self._parts is None or self._parts[0] != (seed, dev):
            cvp = TwinMethod("cvp", "cvp", "cvp_placement")
            twin = ad.make_twin(seed, dev, MapSet(self.rules_name), cvp.scales(ad), ad.fit_draws).eval()
            if self.study != "sl_to_mc":
                paper = load_fit(ad, seed, cvp.fit_name(ad, seed))
                if paper is None:
                    raise FileNotFoundError(f"{ad.model} seed {seed}: no paper CVP fit to start {self.name} from")
                ad.load_temperatures(twin, paper["state"])
            if twin.map_nodes is None:   # convert_hf: the MAP network is the twin in mean_forward_mode
                net = ad.make_twin(seed, dev, "cvp").eval()
                post = variances_from_var_params(net)
                sampler = ad.twin_sampler(net, post, seed, dev)
                ad.configure(self.rules_name, ad.fit_draws)   # the global config back to the prefix twin's base
            else:
                net, post = ad.load(seed, dev)
            for p in [*net.parameters(), *twin.parameters()]:
                p.requires_grad_(False)
            if twin.map_nodes is None:
                split = HeadSplit(twin, net, set(post))
            else:
                split, sampler = Split(twin, net.eval()), ad.sampler(post, dev)
                split.compile = COMPILE and torch.device(dev).type == "cuda"
            self._parts = ((seed, dev), Parts(twin, split, sampler,
                {k: v.clone() for k, v in twin.vector_state().items()}))
        return self._parts[1]

    def units(self, p: Parts, x1) -> list:
        with torch.no_grad():
            return list(p.split.twin_at(x1, [self.pt])[self.pt].mean.shape[1:])

    # ── fit ──────────────────────────────────────────────────────────────

    def data(self, ad: ModelAdapter, seed: int, dev) -> tuple:
        """(Fit loader, holdout loader, None): the pool images, or for a plan that ends in cvp its suffix input (mean,
        var, pool row) cached on the CPU (mc: the first S weight draws of each pool batch, HYBRID_POOL_STREAM)."""
        pool, bs = ad.pool(seed), self.knobs(ad)["batch"]
        fit_ids, hold_ids = self.split(ad, seed)
        if self.frozen:
            return self.frozen_data(ad, seed, dev, pool, fit_ids, hold_ids, bs)
        if self.plan().segments[-1].mode != "cvp":
            return (ad.loader(Subset(pool, fit_ids.tolist()), bs, shuffle=True, seed=seed),
                ad.loader(Subset(pool, hold_ids.tolist()), bs), None)
        p = self.parts(ad, seed, dev)
        m, v, rows = [], [], []
        with torch.no_grad():
            for b, (x, _, r) in enumerate(ad.loader(Subset(pool, [*fit_ids.tolist(), *hold_ids.tolist()]), ad.mc_batch)):
                p.sampler.seed(key(HYBRID_POOL_STREAM, b))
                pair = run_plan(p.split, self.plan(), x.to(dev), draw=lambda k: p.sampler.draw(), stop=1)
                m.append(pair.mean.cpu())
                v.append(pair.var.cpu())
                rows.append(torch.as_tensor(r))
        m, v, rows, n = torch.cat(m), torch.cat(v), torch.cat(rows), len(fit_ids)
        return (DataLoader(TensorDataset(m[:n], v[:n], rows[:n]), batch_size=bs, shuffle=True,
            generator=torch.Generator().manual_seed(seed)), DataLoader(TensorDataset(m[n:], v[n:], rows[n:]),
            batch_size=bs), None)

    @torch.no_grad()
    def frozen_data(self, ad: ModelAdapter, seed: int, dev, pool, fit_ids, hold_ids, bs) -> tuple:
        """(Fit loader, holdout loader, None) over the frozen prefix's output at the site, computed once per pool row
        (cvp / sl: the pair (mean, var); map: the activation and a zero per row); map2mc also sets the per-unit MC std
        of its points' start (INIT_DRAWS weight draws per fit row, HYBRID_POOL_STREAM per batch). The last cache is
        kept for the next method of the same prefix, site and rows (_FROZEN)."""
        tag = (ad.model, seed, str(dev), self.study, self.site, fit_ids.tobytes(), hold_ids.tobytes())
        if tag not in _FROZEN:
            _FROZEN.clear()
            _FROZEN[tag] = self.frozen_cache(ad, seed, dev, pool, fit_ids, hold_ids)
        m, v, rows, self._unit_std = _FROZEN[tag]
        n = len(fit_ids)
        return (DataLoader(TensorDataset(m[:n], v[:n], rows[:n]), batch_size=bs, shuffle=True,
            generator=torch.Generator().manual_seed(seed)), DataLoader(TensorDataset(m[n:], v[n:], rows[n:]),
            batch_size=bs), None)

    def frozen_cache(self, ad: ModelAdapter, seed: int, dev, pool, fit_ids, hold_ids) -> tuple:
        p, plan, i = self.parts(ad, seed, dev), self.plan(), self.site
        p.twin.load_temperatures(p.paper)
        m, v, rows, var_mc, n_init = [], [], [], 0, 0
        for b, (x, _, r) in enumerate(ad.loader(Subset(pool, [*fit_ids.tolist(), *hold_ids.tolist()]), ad.mc_batch)):
            x = x.to(dev, non_blocking=True)
            inp = run_plan(p.split, plan, x, stop=1)
            m.append((inp.mean if isinstance(inp, ParamPair) else inp).float().cpu())
            v.append(inp.var.float().cpu() if isinstance(inp, ParamPair) else torch.zeros(len(x)))
            rows.append(torch.as_tensor(r))
            nf = min(len(x), len(fit_ids) - n_init)   # the batch's fit rows
            if self.study == "map_to_mc" and nf > 0:
                p.sampler.seed(key(HYBRID_POOL_STREAM, b))
                mom = mc_moments(p.split, x[:nf], [i], (INIT_DRAWS,), lambda k: p.sampler.draw())[INIT_DRAWS][i]
                var_mc, n_init = var_mc + mom.var.double().sum(0), n_init + nf
        std = (var_mc / n_init).sqrt().float().to(dev) if self.study == "map_to_mc" else None   # root mean MC var
        return torch.cat(m), torch.cat(v), torch.cat(rows), std

    def loss(self, ad: ModelAdapter, p: Parts, seed: int, dev, units):
        """calibrate's loss: a plan that ends in cvp the twin fit's (fit_loss) from the cached suffix input; else the
        teacher CE of plan_probs (a: fit step t (grad on) draws eps and weights at key t, a holdout batch (grad off) at
        its batch index; b / c: the module's points and draws)."""
        plan, i = self.plan(), self.pt
        if plan.segments[-1].mode == "cvp":
            cs = CounterStream(seed, STREAMS["fit"])

            def nll(m, batch):
                mean, var, ids = batch
                pair = ParamPair(mean.to(dev, non_blocking=True), var.to(dev, non_blocking=True))
                lp = run_plan(p.split, plan, start=1, value=pair)
                finite(lp.mean, lp.var)
                return fit_loss(ad, lp, self.teacher(ids), cs)
            return FIT.objective(nll, "variance scales of the CVP suffix", *FIT.teacher_ce_names(ad.head))
        link = lambda z: heads.probs(ad.head, z)
        if self.frozen:   # the cached site value through the suffix at the module's points and draws

            def nll(m, batch):
                mean, var, ids = batch
                mean = mean.to(dev, non_blocking=True)
                value = mean if self.study == "map_to_mc" else ParamPair(mean, var.to(dev, non_blocking=True))
                q = plan_probs(p.split, plan, None, link, {i: m.points}, m.draw, start=1, value=value)
                finite(q)
                return ce(ad.head, q, self.teacher(ids))
            return FIT.objective(nll, "eps points (the prefix frozen)", *FIT.teacher_ce_names(ad.head))
        step = [0]
        hold_b = {int(r): k // self.knobs(ad)["batch"] for k, r in enumerate(self.split(ad, seed)[1])}

        def nll(m, batch):
            x, _, ids = batch
            x = x.to(dev, non_blocking=True)
            eps, draw = {}, None
            if self.noise == "a":
                if torch.is_grad_enabled():
                    stream, t = HYBRID_FIT_STREAM, step[0]
                    step[0] += 1
                else:
                    stream, t = HYBRID_HOLD_STREAM, hold_b[int(ids[0])]
                eps = {i: counter_rng.normal((plan.s, len(x), *units), key(stream, t), stream=STREAMS["hybrid_fit"],
                    device=dev)}
                draw = keyed(p.sampler, lambda k: key(stream, t * plan.s + k))
            elif self.noise in ("b", "c"):
                eps, draw = {i: m.points}, m.draw
            q = plan_probs(p.split, plan, x, link, eps, draw)
            finite(q)
            return ce(ad.head, q, self.teacher(ids))
        return FIT.objective(nll, "variance scales of the CVP prefix" + " and eps points" * (self.noise == "c"),
            *FIT.teacher_ce_names(ad.head))

    def hybrid(self, p: Parts, units, dev, lr_eps: float | None = None, points: torch.Tensor | None = None) -> Hybrid:
        """The Hybrid of a fixed set: its points (given, or the set's start: N(0, 1); map2mc U(-sqrt 3, sqrt 3) in
        units of the per-unit MC std, trained in those units), trainable at lr_eps, and its suffix weight draws."""
        if self.noise not in ("b", "c"):
            return Hybrid(p.twin)
        start, draw = fixed_set(p.sampler, self.fixed, self.s, units, dev)
        unit = None
        if points is None and self.study == "map_to_mc":
            u = counter_rng.uniform((self.s, *units), key(HYBRID_FIXED_STREAM, self.fixed), stream=STREAMS[
                "hybrid_points"], device=dev)
            start, unit = ((2 * u - 1) * math.sqrt(3)).float(), self._unit_std
        return Hybrid(p.twin, start if points is None else points, None if lr_eps is None else lr_eps / LR,
            SuffixDraws(p.split, self.pt, draw, self.s), unit)

    def fit_one(self, ad: ModelAdapter, lr: float, seed: int, dev, teacher, data) -> tuple[dict, dict]:
        """One lr's fit from the paper scales: lr the scales' (c: the eps lr; the scales stay at LR)."""
        p = self.parts(ad, seed, dev)
        p.twin.load_temperatures(p.paper)
        pos = p.twin.positions()   # the placement's scales (mask 1) in the cvp segment, none when frozen
        keep = set() if self.frozen else {k for k in self.plan().cvp_scales(p.split) if p.twin._mask[k]}
        for k, m in zip(p.twin.layout(), pos):
            m.log_T.requires_grad_(k in keep)
        if self.frozen:
            units = list(next(iter(data[1]))[0].shape[1:])
        else:
            units = self.units(p, next(iter(data[1]))[0][:1].to(dev)) if self.plan().segments[-1].mode != "cvp" else None
        hyb = self.hybrid(p, units, dev, lr if self.noise == "c" else None)
        self.teacher = teacher
        nll = self.loss(ad, p, seed, dev, units)
        n_eps, n_scales = hyb.raw.numel() if self.noise == "c" else 0, p.twin.n_temperatures()
        try:
            rec = FIT.calibrate(hyb, data[0], nll, self.cfg(ad, LR if self.noise == "c" else lr, self.cap(ad), dev,
                seed), es_loader=data[1])
        except FloatingPointError as e:   # a diverged rung (grid_fit never picks it), as the students record it
            print(f"  {self.name} lr {lr:g}: {e}", flush=True)
            rec = {"best_holdout_nll": math.nan, "best_epoch": None, "stopped_epoch": None, "max_epochs": self.cap(ad),
                "hit_epoch_cap": False}
            return rec | {"lr": lr, "n_trainable": n_scales + n_eps, "best_at_first_check": False, "n_eps": n_eps}, None
        finally:
            for m in pos:
                m.log_T.requires_grad_(False)
        state = {"scales": {k: v.clone() for k, v in p.twin.vector_state().items()},
            "eps": hyb.points.detach().cpu().clone() if n_eps else None}
        return FIT.grid_record(rec, lr, n_scales + n_eps) | {"n_eps": n_eps}, state

    @torch.no_grad()
    def fit_kls(self, ad: ModelAdapter, seed: int, dev, fit: dict) -> dict:
        """The KL part of the fit loss (the loss minus the target's entropy, both as batch means like calibrate's
        holdout loss) of a c<j> fit whose plan ends in a sampled segment: {"fit_kl", "holdout_kl"} at the fitted state
        as predict loads it (the fit rows in order, the holdout rows), "start_holdout_kl" at the start (the paper
        scales, the set's start points) and "holdout_entropy" (the fit's best holdout loss minus it: the holdout KL as
        fitted). ad: the model's adapter."""
        if self.noise != "c" or self.plan().segments[-1].mode == "cvp":
            raise ValueError(f"{self.name}: fit_kls needs c<j> points on a sampled suffix")
        ad = self.adapter(ad)
        teacher, data = fit_target(self, ad, seed, dev), self.data(ad, seed, dev)
        fit_ld = ad.loader(data[0].dataset, data[0].batch_size)
        p = self.parts(ad, seed, dev)
        units = list(next(iter(data[1]))[0].shape[1:]) if self.frozen else self.units(p, next(iter(data[1]))[0][:1].to(
            dev))
        self.teacher = teacher
        nll = self.loss(ad, p, seed, dev, units)
        kl = lambda hyb, ld: FIT._holdout_nll(hyb, ld, nll, str(dev)) - FIT.holdout_entropy(ad.head, teacher, ld)
        p.twin.load_temperatures(p.paper)
        out = {"start_holdout_kl": kl(self.hybrid(p, units, dev, self.lr), data[1]),
            "holdout_entropy": FIT.holdout_entropy(ad.head, teacher, data[1])}
        p.twin.load_temperatures(fit["state"]["scales"])
        hyb = self.hybrid(p, units, dev, points=fit["state"]["eps"].to(dev))
        return out | {"fit_kl": kl(hyb, fit_ld), "holdout_kl": kl(hyb, data[1])}

    # ── predict and cost ─────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, ad, seed, fit, ctx) -> dict:
        """The test predictive at the fitted scales (_paper: the paper's): a plan that ends in cvp its logit Gaussian
        through the twin readout (mc: the restart curve's draws); cvp2map one point; a sampled suffix its per-draw
        probabilities (a: the restart curve's draws); b / c: the fixed set's S atoms, reduced per test batch to the mean,
        the MI and the per-row energy distance (ctx.ed_points)."""
        self.check_head(ad, "predict")
        dev, plan, i = ctx.dev, self.plan(), self.pt
        p = self.parts(ad, seed, dev)
        p.twin.load_temperatures(p.paper if fit is None else fit["state"]["scales"])
        link = lambda z: heads.probs(ad.head, z)
        hyb = None
        mu, var, probs, row0 = [], [], [], ctx.row0
        qs, mis, eds = [], [], []
        for b, (x, *_) in enumerate(ctx.loader):
            x = x.to(dev, non_blocking=True)
            if hyb is None and self.noise in ("b", "c"):
                hyb = self.hybrid(p, self.units(p, x[:1]), dev,
                    points=fit["state"]["eps"].to(dev) if self.noise == "c" else None)
            if plan.segments[-1].mode == "cvp":
                p.sampler.seed(batch_seed(HYBRID_STREAM, b))
                lp = run_plan(p.split, plan, x, draw=lambda k: p.sampler.draw())
                mu.append(lp.mean.float().cpu())
                var.append(lp.var.float().cpu())
            elif self.noise == "a":
                pair = run_plan(p.split, plan, x, stop=1)
                probs.append(test_draws(ad, p.split, plan, p.sampler, seed, i, pair, b, row0, link).float().cpu())
            elif self.noise is not None:   # the batch's [B, S, K] atoms reduced at once
                pd = link(run_plan(p.split, plan, x, {i: hyb.points}, hyb.draw)).transpose(0, 1).float()
                q = pd.mean(1)
                qs.append(q.cpu())
                mis.append((heads.entropy(ad.head, q) - heads.entropy(ad.head, pd).mean(1)).cpu())
                eds.append(ctx.ed_points(pd, row0))
            else:
                probs.append(link(run_plan(p.split, plan, x)).float().cpu())
            row0 += len(x)
        extra = {"plan": [[g.mode, None if g.until is None else p.split.name(g.until)] for g in plan.segments],
            "site": p.split.name(self.site), "s": self.s, "noise": self.noise, "fixed_set": self.fixed} | (
            {} if self.to is None else {"to": p.split.name(self.to)}) | (
            {} if fit is None else FIT.grid_extra(fit))
        if mu:
            mu, var = torch.cat(mu), torch.cat(var)
            q, mi = predictive(mu, var, ad.readout_kind(), ad.score_batch, dev, ad.head, ad.draw_chunk, ad.probit)
            return {self.name: Output(q, mi, {"kind": "gauss", "mu": mu, "var": var}, extra=extra)}
        if qs:   # fixed points: the predictive is their measure
            ed = {g: torch.cat([e[g] for e in eds]) for g in eds[0]}
            return {self.name: Output(torch.cat(qs), torch.cat(mis), {"kind": "points", "s": self.s, "ed": ed},
                extra=extra)}
        probs = torch.cat(probs)
        if probs.dim() == 2:
            return {self.name: Output(probs, None, {"kind": "point", "probs": probs}, extra=extra)}
        q = probs.mean(1)
        mi = heads.entropy(ad.head, q) - heads.entropy(ad.head, probs).mean(1)
        return {self.name: Output(q, mi, {"kind": "draws", "probs": probs}, extra=extra)}

    def cost(self, ad, seed, ctx) -> dict:
        """flops_rel: the plan's MAP passes, each segment's one-pass FLOPs (split.plan_flops), S x for a sampled one."""
        p = self.parts(ad, seed, ctx.dev)
        x1 = next(iter(ctx.loader))[0][:1].to(ctx.dev)
        plan = self.plan()
        f = plan_flops(p.split, plan, x1)
        total = plan_flops(p.split, Plan((Segment("map"),)), x1)[0]
        return {"flops_rel": sum(v * (plan.s if plan.sampled(k) else 1) for k, v in enumerate(f)) / total}

    def bench_kind(self) -> None:
        return None


def names(ad: ModelAdapter, seed: int = 0) -> tuple[str, ...]:
    """The group "hybrid" at every BLOCK_STRIDE-th block output: the fits first (c<0> before c<j>), then the _paper
    forwards (mc2cvp and cvp2mc a without: restart_curve scores them)."""
    split = HybridMethod("h_map2cvp_at0").parts(ad, seed, torch.device("cpu")).split
    fits, paper = [], []
    for i in block_outputs(split):
        fits += [f"h_map2cvp_at{i}", f"h_cvp2map_at{i}"]
        paper += [f"h_map2cvp_at{i}_paper", f"h_cvp2map_at{i}_paper"]
        for s in S_VALUES:
            sets = range(FIXED_SETS)
            fits += [f"h_mc2cvp_at{i}_S{s}", f"h_cvp2mc_at{i}_S{s}_a", f"h_cvp2maps_at{i}_S{s}_a",
                *(f"h_cvp2mc_at{i}_S{s}_b{j}" for j in sets), *(f"h_cvp2mc_at{i}_S{s}_c{j}" for j in sets)]
            paper += [f"h_cvp2maps_at{i}_S{s}_a_paper", *(f"h_cvp2mc_at{i}_S{s}_b{j}_paper" for j in sets)]
    return (*fits, *paper)
