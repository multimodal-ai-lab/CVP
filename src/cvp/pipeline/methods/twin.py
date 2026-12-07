"""Twin methods: a CVP twin under one set of propagation rules and one Placement of its variance scales.

TwinMethod holds the fit, predict and fit-file protocol (see its docstring); a logit map (a point.LogitTransform
member: T or VS) can join its fit (<b>_Tjoint, <b>_VSjoint). LEGACY_LAYER maps an every-layer CVP method to the fit
file of its placement.
"""
import copy
import math
from types import MappingProxyType

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from cvp.evaluation import heads
from cvp.models.cvp.config import FinalSoftmaxApproximation, config as cvp_config
from cvp.models.cvp.pair import ParamPair
from cvp.models.cvp.readout import final_softmax
from cvp.pipeline import cli, config, fitting as FIT
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.compiling import compiled
from cvp.pipeline.fitting import scale_var
from cvp.pipeline.methods.base import Method, Output, fit_path, load_fit
from cvp.pipeline.placement import PLACEMENTS, Placement
from cvp.sampling import ddp
from cvp.sampling.counter_rng import STREAMS, CounterStream, rows_normal

LR      = 0.01     # CVP's and Streamlining's one lr
N_DRAWS = 1000     # sampled-softmax draws in the fit; an adapter may set its own (fit_draws)
CAP_LAST = 3       # the cap rule: the best check among the last CAP_LAST checks
READOUT_DRAWS = 1000    # the score's sampled-softmax readout draws per test input
READOUT_CHUNK = 100     # readout draws per GPU chunk: READOUT_CHUNK x batch x classes floats at a time
READOUT_SEED  = 0       # the readout's generator seed
LEGACY_LAYER = {"all_sites": "cvp_layer", "layer_noattn": "cvp_layer_noattn"}   # placement -> the stem of the legacy
#                  fit files of the every-layer CVP methods at that placement



def readout(pair: ParamPair, cs: CounterStream) -> torch.Tensor:
    """final_softmax of the logit pair; NOISE "counter" and a sampled output: its draws from cs."""
    if config.NOISE == "cuda" or cvp_config.final_softmax_method != FinalSoftmaxApproximation.SAMPLING:
        return final_softmax(pair)
    eps = cs.normal((cvp_config.final_softmax_samples, *pair.mean.shape), pair.mean.device, pair.mean.dtype)
    return final_softmax(pair, eps)


def sigmoid_readout(ad: ModelAdapter, pair: ParamPair, cs: CounterStream) -> torch.Tensor:
    """The sigmoid head's fit readout: "probit" the adapter's closed form; "sampled" the mean of ad.fit_draws sigmoid
    draws in chunks of 100 (the VQA specs' final_sigmoid; NOISE "counter": the draws from cs)."""
    if ad.readout_kind() == "probit":
        return ad.probit(pair)
    std = pair.var.clamp_min(0).sqrt()
    out = torch.zeros_like(pair.mean)
    n_draws = ad.fit_draws
    for start in range(0, n_draws, 100):
        shape = (min(100, n_draws - start), *pair.mean.shape)
        eps = torch.randn(shape, device=pair.mean.device, dtype=pair.mean.dtype) if config.NOISE == "cuda" else \
            cs.normal(shape, pair.mean.device, pair.mean.dtype)
        out = out + torch.sigmoid(pair.mean + std * eps).sum(0)
    return out / n_draws


def fit_loss(ad: ModelAdapter, pair: ParamPair, target: torch.Tensor, cs: CounterStream) -> torch.Tensor:
    """The twin fits' loss: the soft-target CE of the readout to the teacher (sigmoid: the per-answer BCE summed over
    answers)."""
    if ad.head == "sigmoid":
        return heads.teacher_ce("sigmoid", sigmoid_readout(ad, pair, cs), target)
    return FIT.teacher_ce(readout(pair, cs), target)

@torch.no_grad()
def moments(twin, loader, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """The twin's logit (mean, var) of every test input, float32 on CPU; under --gpus N the loader
    holds this process's batches (Context.loader) and every process gets every row."""
    mus, vs = [], []
    run = compiled(twin, dev, "twin test moments")
    for x, *_ in loader:
        pair = run(x.to(dev, non_blocking=True))
        mus.append(pair.mean.float().cpu())
        vs.append(pair.var.float().cpu())
    return torch.cat(ddp.rows(mus)), torch.cat(ddp.rows(vs))


@torch.no_grad()
def predictive(mu: torch.Tensor, var: torch.Tensor, kind: str, batch: int, dev, head: str = "softmax",
        chunk: int = READOUT_CHUNK, probit=final_softmax, row0: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(Mean predictive, MI) of N_DRAWS draws of the logit Gaussian through the head's link, `chunk`
    draws at a time; "probit": probit(ParamPair) as the predictive, MI from the same draws. NOISE "cuda": one seeded
    generator over every batch and chunk; "counter": each row's draws by its row index (counter_rng.rows_normal; row 0
    of mu is row0), so they do not depend on the batch or the chunk. Under --gpus N each process draws its batches
    (ddp.chunks)."""
    g = torch.Generator(device=dev).manual_seed(READOUT_SEED)
    means, mis = [], []
    for i in ddp.chunks(len(mu), batch):
        m, v = mu[i:i + batch].to(dev), var[i:i + batch].to(dev)
        std = v.clamp_min(0).sqrt()
        acc, ent = torch.zeros_like(m), torch.zeros(len(m), device=dev)
        for start in range(0, READOUT_DRAWS, chunk):
            n = min(chunk, READOUT_DRAWS - start)
            eps = torch.randn(n, *m.shape, device=dev, generator=g) if config.NOISE == "cuda" else rows_normal(row0 + i,
                len(m), start, n, m.shape[1], READOUT_DRAWS, READOUT_SEED, stream=STREAMS["predictive"], device=dev)
            p = heads.probs(head, m + std * eps)
            acc += p.sum(0)
            ent += heads.entropy(head, p).sum(0)
        mean = acc / READOUT_DRAWS
        mi = heads.entropy(head, mean) - ent / READOUT_DRAWS
        if kind == "probit":
            mean = probit(ParamPair(m, v))
        means.append(mean.float().cpu())
        mis.append(mi.float().cpu())
    return torch.cat(ddp.rows(means)), torch.cat(ddp.rows(mis))


class LogitMap(nn.Module):
    """A LogitTransform member's parameters (float32, from its init) as a module that maps a logit ParamPair."""

    def __init__(self, member, k: int):
        super().__init__()
        self.member = member
        self.params = nn.ParameterList([nn.Parameter(p.detach().float()) for p in member.init(k, "cpu")])

    def forward(self, pair: ParamPair) -> ParamPair:
        return self.member.apply_pair(list(self.params), pair)


class MappedTwin(nn.Module):
    """A twin followed by a LogitMap (fitting._t_str prints the twin's scales, held as .model)."""

    def __init__(self, twin: nn.Module, lmap: LogitMap):
        super().__init__()
        self.model, self.lmap = twin, lmap

    def forward(self, x: torch.Tensor) -> ParamPair:
        return self.lmap(self.model(x))


class TwinMethod(Method):
    """A CVP twin under one rule set and one Placement of its variance scales.

    placement None freezes every scale at kappa = 1 (cvp_k1, streamlining_k1; no fit). "cvp_placement" is the
    adapter's every-layer placement (the paper CVP method); any other value is a PLACEMENTS name or a Placement.

        fit         one fixed lr (LR); the "logit" placement fits its one scalar on the cached kappa = 1 logit
                    moments (Streamlining), every other placement fits through the twin on the images (CVP) under the
                    adapter's fit settings (Method.knobs); both minimise the soft-target CE of the readout to the train
                    teacher (calibrate: Adam, holdout early stopping, the epoch or step cap); the sigmoid head
                    minimises the per-answer BCE summed over answers
        predict     the logit moments at score_batch, then N_DRAWS seeded draws through the head's link in the
                    adapter's draw_chunk (a "probit" readout: the closed form); the ED distribution: the logit Gaussian
        protocol    no tag: the fit file fit_<name>_seed<N>.pt (the paper methods); a tag (the <rules>_<p> methods):
                    fit_<method>_n<N><tag>[<fit settings>]_seed<N>.pt, else a legacy fit_<legacy>_seed<N>.pt of the same
                    lr, cap and fit_n, adopted as it is (legacy)
        cap rule    a fit that ends at its epoch (or step) cap with its best holdout check among the last CAP_LAST is
                    refitted once at twice the cap into <stem>x2, and that refit is the method's fit
        logit map   logit_map (a LogitTransform member, its name suffix `joint`): its parameters join the fit (from its
                    init, the same lr, caps and stopping) and map the logit Gaussian before the readout; the fit
                    state is {"scales": the scales, "map": its parameters}. With `after` (a twin method, the suffix
                    `adam`) only the map is fitted, on the cached logit moments of after's fitted twin (Streamlining's
                    protocol: Adam at lr 0.01, LOGIT_BATCH, early stopping); after's fit file sets the scales
    """
    needs = ("teacher",)
    fit_heads = ("softmax", "choice", "sigmoid")
    lr, rank, plateau = LR, None, True
    streams = MappingProxyType({"fit": STREAMS["fit"]})

    def __init__(self, name: str, rules: str, placement: str | Placement | None, fit_n: int | None = None,
            tag: str | None = None, cap_rule: bool = False, logit_map=None, cap_key: str | None = None,
            after: "TwinMethod | None" = None):
        """logit_map: a LogitTransform member fitted with the scales, or alone after the fit of `after`; cap_key:
        the stem of epoch_caps / step_caps (default the method's plain())."""
        self.name, self.outputs, self.rules, self.placement, self.fit_n = name, (name,), rules, placement, fit_n
        self.logit_map, self.cap_key, self.after = logit_map, cap_key, after
        self.fitted, self.cost_key = placement is not None, rules
        self.cached = placement == "logit" or after is not None
        self.tag, self.cap_rule, self.refit = tag, cap_rule, False
        self.settings = {"rules": rules, "scales": placement if not isinstance(placement, Placement) else
            placement.name, "lr": LR, "budget": fit_n, "tag": tag, "cap_rule": cap_rule} | ({} if logit_map is None
            else {"logit_map": type(logit_map).__name__}) | ({} if after is None else {"after": after.name,
            "map_fit": "adam_cached"})

    # ── the fit file and the cap rule (TwinMethod: protocol) ──────────────

    def stem(self, ad: ModelAdapter) -> str:
        """The protocol's own fit-file stem <method>_n<N><tag>, x2 for the cap rule's refit, then the fit settings'
        suffix (N: the budget, else the fit_n of the fit's pool)."""
        n = self.fit_n or (ad.on_val() if self.fit_data == "val" else ad).fit_n
        return f"{self.plain()}_n{n}{self.tag}" + "x2" * self.refit + self.suffix()

    def stage(self, refit: bool) -> "TwinMethod":
        """The cap rule's first fit (refit False) or its refit at twice the cap, as a plain method."""
        a = copy.copy(self)
        a.cap_rule, a.refit = False, refit
        return a

    def same_protocol(self, ad: ModelAdapter, fit: dict | None) -> bool:
        """A legacy fit made at this protocol's lr, epoch cap and N (the alias rule; a size-sweep fit records N
        as its size, fit_n the pool)."""
        return fit is not None and fit["lr"] == LR and fit["grid"][LR]["max_epochs"] == self.cap(ad) and \
            fit.get("size", fit.get("fit_n")) == (self.fit_n or ad.fit_n)

    def late(self, ad: ModelAdapter, seed: int, fit: dict | None) -> bool:
        """The cap rule: the fit ended at its cap with its best check among the last CAP_LAST checks (checks every
        max(1, ES_EVERY // examples per epoch) epochs, calibrate)."""
        if fit is None or not fit["grid"][fit["lr"]]["hit_epoch_cap"]:
            return False
        r = fit["grid"][fit["lr"]]
        k = self.knobs(ad)
        bs, n = k["batch"], len(self.split(self.adapter(ad), seed)[0])
        check = k["check_every_examples"]
        every = 1 if check is None else max(1, check // (bs * math.ceil(n / bs)))
        return r["best_epoch"] > r["max_epochs"] - CAP_LAST * every

    def fit_name(self, ad: ModelAdapter, seed: int) -> str:
        if self.tag is None:
            return self.name
        first = self.stem(ad)
        if self.refit:
            return first
        legacy = self.legacy(ad)
        if not fit_path(ad, seed, first).exists() and self.same_protocol(ad, load_fit(ad, seed, legacy)):
            first = legacy
        if self.cap_rule and self.late(ad, seed, load_fit(ad, seed, first)):
            return self.stage(True).stem(ad)
        return first

    def legacy(self, ad: ModelAdapter) -> str:
        """The legacy fit file's stem (TwinMethod: protocol): the name, an every-layer CVP method's LEGACY_LAYER
        method (its _n<N> suffix kept)."""
        p = self.scales(ad)
        if self.rules != "cvp" or p.name not in LEGACY_LAYER:
            return self.name
        return LEGACY_LAYER[p.name] + self.name[len(self.plain()):]

    def scales(self, ad: ModelAdapter) -> Placement | None:
        if self.placement is None or isinstance(self.placement, Placement):
            return self.placement
        return PLACEMENTS[ad.cvp_placement if self.placement == "cvp_placement" else self.placement]

    def scales_name(self, ad: ModelAdapter) -> str | None:
        """The fit protocol's `scales`: the placement of a fit through the twin (the paper method: cvp_placement), None
        for the cached logit scalar."""
        return None if self.cached else self.scales(ad).name

    def cap(self, ad: ModelAdapter) -> int:   # an _n<N> method: its stem's cap x pool / N; the cap rule's refit: twice that
        return self.budget_cap(ad, ad.epoch_caps.get(self.cap_key or self.plain(), FIT.TEMP_EPOCHS) * (2 if self.refit
            else 1))

    def step_cap(self, ad: ModelAdapter) -> int | None:   # as cap: x pool / N, twice for the cap rule's refit
        cap = ad.step_caps.get(self.cap_key or self.plain())
        return None if cap is None else self.budget_cap(ad, cap * (2 if self.refit else 1))

    def knobs(self, ad: ModelAdapter) -> dict:
        return super().knobs(ad) | {"readout_draws": ad.fit_draws}

    def protocol(self, ad: ModelAdapter) -> dict:
        return {} if self.tag is None else {"tag": self.tag, "cap_rule_refit": self.refit}

    def check_prev(self, prev) -> None:
        pass

    def fit(self, ad, seed, dev) -> dict | None:
        """grid_fit's record (None: nothing to fit). Under the cap rule a late first fit is saved here and the refit
        at twice the cap returned, so the driver saves each under fit_name."""
        if not self.fitted:
            return None
        if not self.cap_rule:
            return FIT.grid_fit(self, ad, seed, dev)
        first, refit = self.stage(False), self.stage(True)
        rec = FIT.grid_fit(first, ad, seed, dev)
        if not self.late(ad, seed, rec if rec is not None else load_fit(ad, seed, first.fit_name(ad, seed))):
            return rec
        if rec is not None:
            cli.save_pt(fit_path(ad, seed, first.fit_name(ad, seed)), rec)
        print(f"  {self.name} seed {seed}: cap rule, best check late at the cap -> refit at {refit.cap(ad)} epochs "
            f"({refit.fit_name(ad, seed)})", flush=True)
        return FIT.grid_fit(refit, ad, seed, dev)

    def split(self, ad: ModelAdapter, seed: int) -> tuple:
        """(fit rows, holdout rows) of the pool the fit reads; ad: the method's adapter (Method.adapter)."""
        return ad.fit_split(seed)

    def data(self, ad: ModelAdapter, seed: int, dev) -> tuple:
        """(Fit loader, holdout loader); cached: the T = 1 logit moments of the rules (with `after`: of its fitted
        twin)."""
        pool = ad.pool(seed)
        fit_ids, hold_ids = self.split(ad, seed)
        fit_ld = ad.loader(Subset(pool, fit_ids.tolist()), ad.fit_batch, shuffle=True, seed=seed)
        hold_ld = ad.loader(Subset(pool, hold_ids.tolist()), ad.fit_batch)
        if self.cached:
            twin = ad.make_twin(seed, dev, self.rules, None, ad.fit_draws) if self.after is None else \
                self.after.fitted_twin(ad, seed, dev, self.kept_fit(ad, seed), ad.fit_draws).eval()
            fit_ld = DataLoader(FIT.cache_logits(twin, fit_ld, dev), batch_size=FIT.LOGIT_BATCH, shuffle=True,
                generator=torch.Generator().manual_seed(seed))
            hold_ld = DataLoader(FIT.cache_logits(twin, hold_ld, dev), batch_size=FIT.LOGIT_BATCH)
            del twin
        return fit_ld, hold_ld, None

    def fit_one(self, ad: ModelAdapter, lr: float, seed: int, dev, teacher, data) -> tuple[dict, dict]:
        """One lr's fit of a "temp" (through the twin) or "logit" (cached) method."""
        cap = self.cap(ad)
        cs = CounterStream(seed, STREAMS["fit"])
        lmap = None if self.logit_map is None else LogitMap(self.logit_map, ad.n_classes)
        n_map = 0 if lmap is None else sum(p.numel() for p in lmap.parameters())
        also = "" if lmap is None else f" (and {n_map} of the logit map {type(self.logit_map).__name__})"
        if not self.cached:
            twin = ad.make_twin(seed, dev, self.rules, self.scales(ad), ad.fit_draws)
            model = twin if lmap is None else MappedTwin(twin, lmap).to(dev)

            def nll(m, batch):
                x, _, ids = batch
                return fit_loss(ad, m(x.to(dev)), teacher(ids), cs)
            FIT.objective(nll, "variance scales" + also, *FIT.teacher_ce_names(ad.head))
            rec = FIT.calibrate(model, data[0], nll, self.cfg(ad, lr, cap, dev, seed), es_loader=data[1])
            n_par, state = twin.n_temperatures(), ad.temperature_state(twin)
        else:
            ad.configure(self.rules, ad.fit_draws)
            m = FIT.LogitT()
            m.log_T.requires_grad_(self.after is None)   # after: the moments carry after's scales, only the map fits
            m.lmap = lmap
            m = m.to(dev)

            def nll(m, batch):
                mean, var, ids = batch
                pair = ParamPair(mean.to(dev), scale_var(var.to(dev), m.log_T.exp()))
                return fit_loss(ad, pair if m.lmap is None else m.lmap(pair), teacher(ids), cs)
            FIT.objective(nll, "logit map" if self.after else "logit-variance scale" + also,
                *FIT.teacher_ce_names(ad.head))
            rec = FIT.calibrate(m, data[0], nll, self.cfg(ad, lr, cap, dev), es_loader=data[1])
            n_par, state = int(self.after is None), {"log_T": m.log_T.detach().cpu().clone()}
        if lmap is None:
            return FIT.grid_record(rec, lr, n_par), state
        params = [p.detach().cpu().clone() for p in lmap.params]
        print(f"  {self.name}: logit map {self.logit_map.map_fields(params)}", flush=True)
        return FIT.grid_record(rec, lr, n_par + n_map), {"scales": state, "map": params}

    def kept_fit(self, ad: ModelAdapter, seed: int) -> dict:
        """The fit of `after`; raises without its file."""
        fit = load_fit(ad, seed, self.after.fit_name(ad, seed))
        if fit is None:
            raise FileNotFoundError(f"{ad.model} seed {seed} {self.name}: no fit of {self.after.name}; fit it first")
        return fit

    def fitted_twin(self, ad, seed, dev, fit, n_draws: int = READOUT_DRAWS):
        """The twin with the scales of `fit` (None: T = 1; with `after`: after's fit), its sampled readout drawing
        n_draws per input."""
        if self.after is not None:
            return self.after.fitted_twin(ad, seed, dev, self.kept_fit(ad, seed), n_draws)
        twin = ad.make_twin(seed, dev, self.rules, self.scales(ad), n_draws)
        if fit is not None and self.logit_map is not None:
            fit = fit | {"state": fit["state"]["scales"]}
        if fit is not None and self.cached:   # the scalar on the logit variance = the twin's last (logit) position
            ad.load_temperatures(twin, {len(twin.positions()) - 1: fit["state"]["log_T"].reshape(1)})
        elif fit is not None:
            ad.load_temperatures(twin, fit["state"])
        return twin

    def predict(self, ad, seed, fit, ctx) -> dict:
        self.check_head(ad, "predict")
        lmap = None if self.logit_map is None else (self.logit_map, fit["state"]["map"])
        extra = ({} if fit is None else FIT.grid_extra(fit)) | ({} if lmap is None else {"fit_optimizer": "adam"})
        return {self.name: self.output(ad, seed, ctx, fit, lmap, extra)}

    def output(self, ad, seed, ctx, fit, lmap: tuple | None, extra: dict) -> Output:
        """The Output of the twin with the scales of `fit`, its test logit moments mapped by lmap (a LogitTransform
        member, its fitted parameters; None: unmapped) in float64; extra plus the map's fields as row fields."""
        twin = self.fitted_twin(ad, seed, ctx.dev, fit)
        mu, var = moments(twin.eval(), ctx.loader, ctx.dev)
        if lmap is not None:
            member, params = lmap
            params = [p.double() for p in params]
            with torch.no_grad():
                pair = member.apply_pair(params, ParamPair(mu.double(), var.double()))
            mu, var, extra = pair.mean.float(), pair.var.float(), extra | member.map_fields(params)
        q, mi = predictive(mu, var, ad.readout_kind(), ad.score_batch, ctx.dev, ad.head, ad.draw_chunk, ad.probit)
        return Output(q, mi, {"kind": "gauss", "mu": mu, "var": var}, extra=extra)
