"""Learned-point hybrids from cached head inputs, for models whose network loads only in their own venv (the LLMs).

The capture step head_inputs (adapters/llm.py) stores, for every pool and test row, the values at the head input
(site t_fn) and the logits (t_logit): CVP's moments at the paper fit's scales, Streamlining's at T = 1, the MAP
activation, the MAP activation's mean MC variance over the fit rows, and the head's answer rows (BLoB: its LoRA head
with the Bayesian A). HeadCacheHybrid runs the learned-point methods h_{cvp2mc|sl2mc|map2mc}_at<i>_S<s>_c<j>[_frozen] of
hybrid.py with CacheSplit as the split (the suffix: the head, or the identity after the logits) and HeadSampler for
the head's fixed weight draws A_k ~ N(M, Omega^2) (counter stream flat_sampler at the keys of hybrid.fixed_set). A
frozen method runs on the cached arrays alone and never loads the network. A joint method (cvp2mc, sl2mc without
_frozen) runs in the model's venv: LLMPrefix, the adapter's twin up to the site, gives the site value, its scales and
the eps points fitted together (hybrid.py's fit and test pass). methods.resolve picks this class for an adapter with
head_cache.

    a = HeadCacheHybrid("h_cvp2mc_at224_S128_c0_frozen")
"""
import contextlib

import numpy as np
import torch
from torch import nn

from cvp.evaluation import heads, reports
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import fitting as FIT
from cvp.pipeline.flops import count
from cvp.pipeline.methods import hybrid as H
from cvp.pipeline.methods.base import Output, load_fit
from cvp.pipeline.methods.twin import TwinMethod
from cvp.pipeline.split import run_plan
from cvp.sampling import counter_rng
from cvp.sampling.counter_rng import STREAMS

PREFIX = {"cvp_to_mc": "cvp", "sl_to_mc": "sl", "map_to_mc": "map"}   # study -> the cache's prefix
PAPER = {"cvp_to_mc": "cvp", "sl_to_mc": "streamlining"}   # study -> the paper row whose flops_rel is its prefix's cost


class CacheHead(nn.Module):
    """The cached answer rows of the head: z = a W^T, plus scaling (a A^T) B^T for a LoRA head (A: the parameter a
    weight draw writes, a_std its posterior std)."""

    def __init__(self, z: dict):
        super().__init__()
        self.register_buffer("w", torch.as_tensor(z["head_w"]))
        self.lora = "head_a_mean" in z
        if self.lora:
            self.a = nn.Parameter(torch.as_tensor(z["head_a_mean"]), requires_grad=False)
            self.register_buffer("a_std", torch.as_tensor(z["head_a_var"]).sqrt())
            self.register_buffer("b", torch.as_tensor(z["head_b"]))
            self.scaling = float(z["head_scaling"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x @ self.w.T
        return z + self.scaling * (x @ self.a.T) @ self.b.T if self.lora else z


class HeadSampler:
    """The head's weight draws: seed(key), then draw() writes A = M + Omega * eps (eps on counter stream flat_sampler at
    the key) and restores M after; a deterministic head (IVON-LoRA) draws nothing."""

    def __init__(self, head: CacheHead):
        self.head, self.key = head, None

    def seed(self, key: int) -> None:
        self.key = key

    @contextlib.contextmanager
    def draw(self):
        if not self.head.lora:
            yield
            return
        a = self.head.a
        mean = a.detach().clone()
        with torch.no_grad():
            a.add_(self.head.a_std * counter_rng.normal(tuple(a.shape), self.key, stream=STREAMS["flat_sampler"],
                device=a.device))
        try:
            yield
        finally:
            with torch.no_grad():
                a.copy_(mean)


class LLMPrefix(nn.Module):
    """A joint method's prefix: the adapter's twin with hidden=True (adapters/llm.LLMTwin: one log_T vector over the
    sites, masked by the placement) and its value at the cut site (the head-input pair or the logit pair). It is one
    position, the twin, at layout index `site`; the scales up to the site train (a later one gets no gradient). log_T and
    _mask are those scales, for the fit's printout."""

    def __init__(self, twin: nn.Module, site: int, sites: list):
        super().__init__()
        self.net, self.site, self.k = twin, site, sites.index(site)

    @property
    def log_T(self) -> torch.Tensor:
        return self.net.log_T[:self.site + 1]

    @property
    def _mask(self) -> torch.Tensor:
        return self.net._mask[:self.site + 1]

    def forward(self, x) -> ParamPair:
        return self.net(x)[self.k]

    def positions(self) -> list:
        return [self.net]

    def layout(self) -> list:
        return [self.site]

    def n_temperatures(self) -> int:
        return int(self._mask.sum()) if self.net.log_T.requires_grad else 0

    def vector_state(self) -> dict:
        return {"log_T": self.net.log_T.detach().cpu().clone()}

    def load_temperatures(self, state: dict) -> None:
        v = state["log_T"]
        if v.shape != self.net.log_T.shape:
            raise RuntimeError(f"log_T: fitted {tuple(v.shape)}, twin {tuple(self.net.log_T.shape)}")
        with torch.no_grad():
            self.net.log_T.copy_(v)


class CacheSplit:
    """The split interface the learned points read (hybrid.SuffixDraws, split.run_plan): the two sites (head input,
    logits), map_suffix the head after the head input and the identity after the logits; with a prefix (a joint
    method) twin_run from the input to its site, and scale_sites the twin's scales 0..until."""

    compile = False

    def __init__(self, sites: list, names: list, head: CacheHead, prefix: LLMPrefix | None = None):
        self.sites, self.names, self.head, self._id = list(sites), dict(zip(sites, names)), head, nn.Identity()
        self.prefix = prefix

    def name(self, i: int) -> str:
        return self.names[i]

    def suffix_params(self, i: int) -> set[str]:
        return {n for n, _ in self.head.named_parameters()} if i == self.sites[0] else set()

    def map_suffix(self, i: int) -> nn.Module:
        return self.head if i == self.sites[0] else self._id

    def map_run(self, start: int, value, until: int | None) -> torch.Tensor:
        if start not in self.sites or until is not None:
            raise ValueError(f"the cached split runs only from a site {self.sites} to the logits")
        return self.map_suffix(start)(value)

    def scale_sites(self, start: int | None, until: int | None) -> list[int]:
        if start is not None or until not in self.sites:
            raise ValueError(f"the cached split's twin runs only from the input to a site {self.sites}")
        return list(range(until + 1))

    def twin_run(self, start: int | None, value, until: int | None) -> ParamPair:
        if self.prefix is None or start is not None or until != self.prefix.site:
            raise ValueError(f"the cached split's twin runs only from the input to the prefix's site (prefix "
                f"{None if self.prefix is None else self.prefix.site}, asked {start} -> {until})")
        return self.prefix(value)

    def twin_at(self, x, idx) -> dict[int, ParamPair]:
        return {i: self.twin_run(None, x, i) for i in idx}


class NoScales(nn.Module):
    """The frozen prefix's twin: the capture applied its scales, so it has none (log_T empty, for the fit's printout)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("log_T", torch.zeros(0))

    def positions(self) -> list:
        return []

    def layout(self) -> list:
        return []

    def n_temperatures(self) -> int:
        return 0

    def vector_state(self) -> dict:
        return {}

    def load_temperatures(self, state: dict) -> None:
        if state:
            raise ValueError("the cached prefix has no scales to load")


class HeadCacheHybrid(H.HybridMethod):
    """A learned-point hybrid (cvp2mc, sl2mc, map2mc at the head input or the logits) with the cached head of
    ad.head_cache_path(seed): frozen on the cached arrays, joint through LLMPrefix; its fit and points are
    HybridMethod's."""

    def __init__(self, name: str):
        super().__init__(name)
        if self.study not in PREFIX or self.noise != "c":
            raise ValueError(f"method {name!r}: the cached head inputs run only the learned points c<j> of "
                f"{sorted(PREFIX)}")
        self._cache = None

    def cache_path(self, ad, seed: int):
        return ad.head_cache_path(seed)

    def cache(self, ad, seed: int) -> dict:
        if self._cache is None or self._cache[0] != seed:
            with np.load(self.cache_path(ad, seed)) as z:
                self._cache = (seed, {k: z[k] for k in z.files})
        return self._cache[1]

    def arrays(self, ad, seed: int, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean [N, *units], variance [N, *units]; map: zeros [N]) of the site's prefix value on the split's rows."""
        z = self.cache(ad, seed)
        tag = f"{split}_{PREFIX[self.study]}_{self.site_key(z)}"
        m = torch.as_tensor(z[f"{tag}_mean"])
        return m, torch.zeros(len(m)) if self.study == "map_to_mc" else torch.as_tensor(z[f"{tag}_var"])

    def site_key(self, z: dict) -> str:
        sites = z["sites"].tolist()
        if self.site not in sites:
            raise ValueError(f"{self.name}: site {self.site} is not a cached site {sites} ({z['site_names']})")
        return ("fn", "logit")[sites.index(self.site)]

    def parts(self, ad, seed: int, dev) -> H.Parts:
        """The cached head, its split and sampler; frozen: no scales; joint: LLMPrefix at its start scales
        (prefix_twin), the rule set configured on every call (the global config is the last configured method's)."""
        if not self.frozen:
            ad.configure(self.rules_name, ad.fit_draws)
        if self._parts is None or self._parts[0] != (seed, dev):
            z = self.cache(ad, seed)
            head, sites = CacheHead(z).to(dev), z["sites"].tolist()
            prefix = None if self.frozen else self.prefix_twin(ad, seed, dev, sites)
            split = CacheSplit(sites, z["site_names"].tolist(), head, prefix)
            self._parts = ((seed, dev), H.Parts(NoScales() if prefix is None else prefix, split, HeadSampler(head),
                {} if prefix is None else prefix.vector_state()))
        return self._parts[1]

    def prefix_twin(self, ad, seed: int, dev, sites: list) -> LLMPrefix:
        """LLMPrefix of the adapter's twin under the method's rules at the paper CVP placement, at the paper CVP fit's
        scales (cvp2mc; raises without that fit) or at T = 1 (sl2mc), its scales frozen until the fit."""
        cvp = TwinMethod("cvp", "cvp", "cvp_placement")
        prefix = LLMPrefix(ad.build_twin(seed, dev, cvp.scales(ad), hidden=True).eval(), self.site, sites)
        prefix.net.log_T.requires_grad_(False)
        if self.study == "cvp_to_mc":
            paper = load_fit(ad, seed, cvp.fit_name(ad, seed))
            if paper is None:
                raise FileNotFoundError(f"{ad.model} seed {seed}: no paper CVP fit to start {self.name} from")
            prefix.load_temperatures(paper["state"])
        return prefix

    def data(self, ad, seed: int, dev) -> tuple:
        if not self.frozen:
            return super().data(ad, seed, dev)
        fit_ids, hold_ids = self.split(ad, seed)
        return self.frozen_data(ad, seed, dev, None, fit_ids, hold_ids, self.knobs(ad)["batch"])

    def frozen_cache(self, ad, seed: int, dev, pool, fit_ids, hold_ids) -> tuple:
        """The cached pool rows, fit rows first; map2mc's unit: the root of the cached mean MC variance."""
        order = torch.as_tensor(np.concatenate([fit_ids, hold_ids]))
        m, v = self.arrays(ad, seed, "pool")
        z = self.cache(ad, seed)
        std = torch.as_tensor(z[f"map_unit_var_{self.site_key(z)}"]).sqrt().float().to(dev) \
            if self.study == "map_to_mc" else None
        return m[order].float(), v[order].float(), order, std

    @torch.no_grad()
    def predict(self, ad, seed, fit, ctx) -> dict:
        """The fixed set's S atoms on the test rows, reduced per batch of score_batch rows (hybrid.predict); frozen:
        from the cached test rows; joint: hybrid.predict through the twin at the fitted scales."""
        if not self.frozen:
            return super().predict(ad, seed, fit, ctx)
        self.check_head(ad, "predict")
        dev, plan, i = ctx.dev, self.plan(), self.pt
        p = self.parts(ad, seed, dev)
        m, v = self.arrays(ad, seed, "test")
        if len(m) != len(ctx.ids) or ctx.row0 != 0:
            raise RuntimeError(f"{ad.model} seed {seed}: {len(m)} cached test rows, the reference has {len(ctx.ids)}")
        hyb = self.hybrid(p, list(m.shape[1:]), dev, points=fit["state"]["eps"].to(dev))
        qs, mis, eds = [], [], []
        for r in range(0, len(m), ad.score_batch):
            mean = m[r:r + ad.score_batch].to(dev)
            value = mean if self.study == "map_to_mc" else ParamPair(mean, v[r:r + ad.score_batch].to(dev))
            pd = heads.probs(ad.head, run_plan(p.split, plan, None, {i: hyb.points}, hyb.draw, start=1,
                value=value)).transpose(0, 1).float()
            q = pd.mean(1)
            qs.append(q.cpu())
            mis.append((heads.entropy(ad.head, q) - heads.entropy(ad.head, pd).mean(1)).cpu())
            eds.append(ctx.ed_points(pd, r))
        extra = {"plan": [[g.mode, None if g.until is None else p.split.name(g.until)] for g in plan.segments],
            "site": p.split.name(self.site), "s": self.s, "noise": self.noise, "fixed_set": self.fixed,
            "head_cache": self.cache_path(ad, seed).name} | FIT.grid_extra(fit)
        ed = {g: torch.cat([e[g] for e in eds]) for g in eds[0]}
        return {self.name: Output(torch.cat(qs), torch.cat(mis), {"kind": "points", "s": self.s, "ed": ed},
            extra=extra)}

    def cost(self, ad, seed, ctx) -> dict:
        """flops_rel: the prefix's (MAP 1, else the ported paper row's) plus S x one point's transition (mean + std x
        eps) and suffix (flops.count) over the ported report's MAP FLOPs per prompt."""
        rep = reports.load(ad.model, seed)
        p = self.parts(ad, seed, ctx.dev)
        a = self.arrays(ad, seed, "test")[0][:1].to(ctx.dev)
        f, _ = count(lambda: p.split.map_run(self.site, a + a * a, None))
        pre = 1.0 if self.study == "map_to_mc" else rep["methods"][rep["paper_methods"][PAPER[self.study]]]["flops_rel"]
        return {"flops_rel": pre + self.s * f / rep["flops"]["flops_per_prompt"]["map"]}
