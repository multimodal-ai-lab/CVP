"""The method interface of the pipeline: Output, Method, Context and the helpers that every method shares.

A method is one method of a report. It saves its fit as fit_<name>_seed<N>.pt (fit_path) and returns the test
distributions of its report rows (predict). A fitted method has three fit settings (set_fit): the objective
(OBJECTIVES: the KL to the MC teacher, or the labels' NLL through Labels), the fit data (FIT_DATA: the train pool, the
held-out validation split of ModelAdapter.on_val, or half A of the test set of ModelAdapter.on_testa with the test
reference as the teacher, RefTeacher) and the stop rule (STOPS: the paper's early stopping on the
holdout loss, or on its KL part, the loss minus the target's holdout entropy, at the lr of the paper rule's fit).
The driver turns every Output into a row through heads, fidelity, the energy distance and rho_MI, so every method
carries every metric. stored_output reads a stored method's saved predictive. grid_fit runs a twin or student fit: a fixed lr, or the lr grid on seed 0 with ladder extensions past an
edge winner and the seed-0 winner on later seeds. FIT_DIR is where fit files live (None: beside the report; run
--fit_dir).
"""
import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
from torch.utils.data import Subset

from cvp.evaluation import heads, reports
from cvp.pipeline import fitting as FIT, tolerance as TOL
from cvp.pipeline.adapters.base import HOLDOUT, ModelAdapter
from cvp.sampling import ddp

FIT_DIR: Path | None = None   # run.py --fit_dir
RESUME = False                # run.py --resume: a long fit continues from its last checkpoint
SUBSET_SEED = 0               # budget methods: their fit rows are prefixes of this seeded permutation
OBJECTIVES = {"kl_teacher": "", "label_nll": "_obj-nll"}   # objective (heads.OBJECTIVES) -> its method-name suffix
FIT_DATA = {"train_pool": "", "val": "_on-val", "testa": "_on-testa"}   # fit data -> its method-name suffix
STOPS = {"paper": "", "kl": "_stop-kl"}                    # stop rule -> its method-name suffix
DEFAULT_FIT = ("kl_teacher", "train_pool", "paper")


def budget_split(split: tuple, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit rows, holdout rows) of a budget method at N = n from a whole split (fit rows, holdout rows): the first
    round((1 - HOLDOUT) n) rows of one seeded permutation (SUBSET_SEED) of the fit rows, sorted, and the whole holdout
    (nested, 100 c 300 c 1000 c 3000, early stopping on the same holdout as N = fit_n)."""
    fit_ids, hold_ids = split
    k = round((1 - HOLDOUT) * n)
    if k > len(fit_ids):
        raise ValueError(f"N = {n} needs {k} fit rows, the split has {len(fit_ids)}")
    return np.sort(np.random.default_rng(SUBSET_SEED).permutation(fit_ids)[:k]), hold_ids


def fresh_rng(seed: int) -> None:
    """Before every grid rung: the CPU and every CUDA generator at the training seed, so a fit (a student's LoRA init,
    the sampled readout of a CVP fit under NOISE "cuda") repeats in any run order. The fit records the seed
    (torch_seed); the stored fits without it drew from unrecorded seeds."""
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Output:
    """One report row's test distribution: q [N, K] the predictive (None for a blocked output), mi [N] (None: a point
    mass), spec: the energy distance's distribution ({kind: point | gauss | dirich, ...}; None: an ED hole), blocks
    (MC-m: per disjoint draw block {"record": per-example record, "ed": {geom: per-example ED}}; the row is the mean
    of the blocks' metric values), extra (row fields: the fit's record, T, alpha, ...)."""
    q: torch.Tensor | None
    mi: torch.Tensor | None
    spec: dict | None
    blocks: list | None = None
    extra: dict = field(default_factory=dict)


class Method:
    """One method of a report. fit(ad, seed, dev) returns the fit record, or None when there is nothing to fit;
    predict(ad, seed, fit, ctx) returns {output: Output}; cost(ad, seed, ctx) returns the rows' FLOP fields;
    sig(fit) says what identifies a fit in a row. needs lists the inventory inputs (teacher / test_ref / draws /
    report); heads and fit_heads list the heads that predict and fit serve."""
    name: str
    outputs: tuple = ()
    needs: tuple = ()
    settings: dict = MappingProxyType({})
    heads: tuple = reports.HEADS
    fit_heads: tuple = reports.HEADS
    fitted: bool = False
    cached: bool = False          # the fit reads cached logit moments (twin.py: the "logit" placement)
    streams: dict = MappingProxyType({})   # its counter_rng streams (config.NOISE "counter"), for the provenance
    cost_key: str | None = None   # cost(): the FLOP table entry of a method outside it (a twin: its rules)

    def fit(self, ad: ModelAdapter, seed: int, dev) -> dict | None:
        return None

    def predict(self, ad: ModelAdapter, seed: int, fit: dict | None, ctx: "Context") -> dict:
        raise NotImplementedError

    def fit_name(self, ad: ModelAdapter, seed: int) -> str:
        """The stem of the method's fit file fit_<stem>_seed<N>.pt (twin.py: a protocol's own names)."""
        return self.name

    def bench_kind(self) -> str | None:
        """The bench FLOP cell kind it costs like (score.FLOP_KINDS: its own entry, else cost_key's), None: no cell
        (an ablation rule set): no flops_rel_full."""
        from cvp.pipeline import score as SC
        return SC.FLOP_KINDS.get(self.name, SC.FLOP_KINDS.get(self.cost_key))

    def cost(self, ad: ModelAdapter, seed: int, ctx: "Context") -> dict:
        """flops_rel from the FLOP table (ctx.flops), flops_rel_full from the bench cells (port_reports.add_flops_full):
        a paper method's own entry, any other method the entry of the unit it costs like (cost_key)."""
        from cvp.pipeline import score as SC
        rel = ctx.flops["relative_to_map"]
        out = {"flops_rel": rel[self.name if self.name in rel else self.cost_key]}
        if ad.bench_flops and (kind := self.bench_kind()):
            out["flops_rel_full"] = SC.load_flops()[f"{ad.bench_flops}_{kind}"] / SC.load_flops()[f"{ad.bench_flops}_map"]
        return out

    def sig(self, fit: dict | None) -> list | None:
        """A grid fit's (fit_lr, fit_flags) plus a Proxy-EnD2 refit's proxy_mkl; a stored method its
        source."""
        if fit is None:
            return None
        if "stored" in fit:
            return ["stored", fit["stored"]]
        proxy = fit.get("protocol", {}).get("proxy_mkl")
        return [fit["lr"], fit["flags"]] + ([proxy] if proxy else [])

    fit_n: int | None = None   # an _n<N> method (a budget method): N, its fit rows a nested subset (budget_split)
    plateau: bool = False      # a grid fit's plateau lr schedule (a twin fit: the adapter's fit_plateau)
    objective, fit_data, stop = DEFAULT_FIT   # the fit settings (set_fit)
    label_fit: bool = True     # its fit can take the objective label_nll
    kl_stop: bool = True       # its loss is a soft-target CE plus KLs, so the stop rule "kl" applies
    es_offset: float = 0.0     # the stop rule's zero of the running fit (grid_fit)

    @property
    def lrs(self) -> tuple:
        """The seed-0 lr grid of a fit without a fixed lr (grid_fit): FIT.LORA_LRS when it is read."""
        return FIT.LORA_LRS

    def suffix(self) -> str:
        """The fit settings' name suffix: _obj-<objective>, _on-<fit data>, _stop-<rule>; "" for the defaults."""
        return OBJECTIVES[self.objective] + FIT_DATA[self.fit_data] + STOPS[self.stop]

    def plain(self) -> str:
        """The method's stem: its name without the fit settings' suffix and the _n<N> budget suffix (the key of
        epoch_caps and step_caps)."""
        return re.sub(r"_n\d+$", "", self.name.removesuffix(self.suffix()))

    def fit_settings(self) -> dict:
        """{} for the default settings, else {"objective", "fit_data"} (and "stop" where it is not the paper's): what
        the fit file and the fit signature add."""
        if (self.objective, self.fit_data, self.stop) == DEFAULT_FIT:
            return {}
        return {"objective": self.objective, "fit_data": self.fit_data} | ({} if self.stop == "paper" else
            {"stop": self.stop})

    def set_fit(self, objective: str, fit_data: str, stop: str = "paper") -> "Method":
        """This method under a fit objective, fit data and stop rule: its name gets their suffix, its needs the target's
        file (the teacher, the validation teacher, none for the labels). Raises ValueError for a method without a fit,
        a label objective on a method whose fit needs the teacher's spread (L-EDD, Proxy-EnD2), or the stop rule "kl"
        on a loss without a KL form (Proxy-EnD2)."""
        if not self.fitted:
            raise ValueError(f"method {self.name!r}: no fit, so no fit settings")
        if objective != "kl_teacher" and not self.label_fit:
            raise ValueError(f"method {self.name!r}: its fit distils the teacher's spread, not labels ({objective})")
        if stop == "kl" and not self.kl_stop:
            raise ValueError(f"method {self.name!r}: its loss is not a soft-target CE plus KLs, no KL stop rule")
        self.objective, self.fit_data, self.stop = objective, fit_data, stop
        self.name += self.suffix()
        self.outputs = (self.name,)
        self.settings = dict(self.settings) | self.fit_settings()
        target = () if objective != "kl_teacher" else {"train_pool": ("teacher",), "val": ("val_teacher",),
            "testa": ("test_ref",)}[fit_data]
        self.needs = tuple(r for r in self.needs if r != "teacher") + target
        return self

    def fit_sig(self, fit: dict | None) -> list | None:
        """sig(fit), plus fit_settings() where they are not the defaults: the signature a row stores (fit_sig)."""
        s = self.sig(fit)
        return s if s is None or not self.fit_settings() else [*s, self.fit_settings()]

    def step_cap(self, ad: ModelAdapter) -> int | None:
        """The optimizer-step cap of the fit (ad.step_caps of the stem; None: the epoch cap), x pool / N for a budget
        method."""
        cap = ad.step_caps.get(self.plain())
        return None if cap is None else self.budget_cap(ad, cap)

    def knobs(self, ad: ModelAdapter) -> dict:
        """The settings of a grid fit: the batch, the accumulation, the holdout-check interval in fit examples (None:
        every epoch end), the step cap and the plateau schedule; the adapter's fit settings (a twin fit on cached logit
        moments: its own)."""
        if self.cached:
            return {"batch": FIT.LOGIT_BATCH, "accum": 1, "check_every_examples": FIT.ES_EVERY, "step_cap": None,
                "plateau": True}
        return {"batch": ad.fit_batch, "accum": ad.accum, "check_every_examples": ad.check_every,
            "step_cap": self.step_cap(ad), "plateau": self.plateau and ad.fit_plateau}

    def cfg(self, ad: ModelAdapter, lr: float, cap: int, dev, seed: int | None = None) -> FIT.CalibConfig:
        """The CalibConfig of one grid fit at lr and the epoch cap (knobs). seed given: a long fit, with best / last
        checkpoints beside its fit file (fit_<name>_seed<N>.lr<lr>.{best,last}.pt)."""
        k = self.knobs(ad)
        stem = None if seed is None else Path(f"{fit_path(ad, seed, self.fit_name(ad, seed)).with_suffix('')}.lr{lr:g}")
        return FIT.cfg_for(lr, cap, dev, k["plateau"], k["accum"], k["check_every_examples"], k["step_cap"], stem,
            RESUME, self.es_offset)

    def paper_stop(self) -> "Method":
        """This method under the paper's stop rule (its fit gives a "kl" fit's lr: grid_fit)."""
        a = copy.copy(self)
        a.name, a.stop = self.name.removesuffix(STOPS[self.stop]), "paper"
        return a

    def adapter(self, ad: ModelAdapter) -> ModelAdapter:
        """The adapter of the method's fit (the one point where the fit settings and the budget meet the fit rows): the
        fit data "val" first switches to ad.on_val() (which raises without a validation split), "testa" to
        ad.on_testa(); a budget method then
        takes a shallow copy whose fit_split is budget_split of the adapter's own split (it nests whatever (fit,
        holdout) rows that split gives); else the adapter itself. ad.fit_n stays the pool size, the caps' reference
        (budget_cap)."""
        if self.fit_data == "val" and ad.fit_data != "val":
            ad = ad.on_val()
        if self.fit_data == "testa" and ad.fit_data != "testa":
            ad = ad.on_testa()
        if self.fit_n is None or vars(ad).get("budget_n") == self.fit_n:   # no budget, or already the budget's copy
            return ad
        own = type(ad).fit_split is not ModelAdapter.fit_split
        if (own and not ad.own_split_budget) or not isinstance(ad.fit_n, int):
            raise NotImplementedError(f"{ad.model}: its own fit split or fit_n {ad.fit_n!r}, no _n<N> methods")
        full, out = ad.fit_split, copy.copy(ad)
        out.fit_split = lambda seed: budget_split(full(seed), self.fit_n)
        out.budget_n = self.fit_n
        return out

    def budget_cap(self, ad: ModelAdapter, cap: int) -> int:
        """The epoch cap of a fit on the whole pool, x pool / N for a budget method (REF_N =
        ad.fit_n)."""
        return cap if self.fit_n is None else round(cap * ad.fit_n / self.fit_n)

    def other_protocol(self, ad: ModelAdapter, seed: int, fit: dict | None) -> str | None:
        """Why an existing fit file at this method's name is another protocol's (student.py: budget methods), else
        None."""
        return None

    def check_head(self, ad: ModelAdapter, step: str) -> None:
        if ad.head not in (self.fit_heads if step == "fit" else self.heads):
            raise NotImplementedError(f"{ad.model} {self.name}: no {step} for the {ad.head} head here")


def fit_path(ad: ModelAdapter, seed: int, name: str) -> Path:
    return ad.fit_path(seed, name, FIT_DIR)


def load_fit(ad: ModelAdapter, seed: int, name: str) -> dict | None:
    p = fit_path(ad, seed, name)
    return torch.load(p, map_location="cpu", weights_only=False) if p.exists() else None


class Labels:
    """The fit target of the objective label_nll: the labels of the pool rows `ids` as distributions
    (heads.label_target), looked up by row like FIT.Teacher; path None (no file)."""
    path = None

    def __init__(self, ad: ModelAdapter, seed: int, ids, dev):
        ys, rows = [], []
        for _, y, r in ad.loader(Subset(ad.pool(seed), sorted(int(i) for i in ids)), ad.fit_batch):
            ys.append(torch.as_tensor(y))
            rows.append(torch.as_tensor(r))
        rows = torch.cat(rows).long()
        self.pos = torch.full((int(rows.max()) + 1,), -1, dtype=torch.long)
        self.pos[rows] = torch.arange(len(rows))
        self.probs = heads.label_target(ad.head, torch.cat(ys), ad.n_classes).to(dev)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        pos = self.pos[ids.cpu().long()]
        if (pos < 0).any():
            raise KeyError(f"Labels: rows {ids[pos < 0].tolist()[:5]} are not among the fit rows")
        return self.probs[pos.to(self.probs.device)]


class RefTeacher:
    """The fit target of the fit data "testa": the test reference's MC predictive (mean_probs) of the test rows `ids`,
    looked up by row like FIT.Teacher; every other row is NaN, so a row outside the fit split fails the fit loudly."""

    def __init__(self, ad: ModelAdapter, seed: int, ids, dev):
        self.path = ad.testref_path(seed)
        with np.load(self.path) as z:
            if not np.array_equal(z["question_id"], ad.test_ids(seed)):
                raise RuntimeError(f"{self.path}: its rows are not the test set's")
            probs = torch.as_tensor(z["mean_probs"], dtype=torch.float32)
        ids = torch.as_tensor(np.asarray(ids)).long()
        self.probs = torch.full_like(probs, math.nan)
        self.probs[ids] = probs[ids]
        self.probs = self.probs.to(dev)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return self.probs[ids.to(self.probs.device)]


def fit_target(method: Method, ad: ModelAdapter, seed: int, dev):
    """What a grid fit compares its predictive with (heads.OBJECTIVES): FIT.Teacher of ad.teacher_path, RefTeacher of
    the fit split's rows (the fit data "testa"), or Labels of the fit split's rows (label_nll). ad: the method's
    adapter (Method.adapter)."""
    if heads.OBJECTIVES[method.objective][0] == "labels":
        return Labels(ad, seed, np.concatenate(ad.fit_split(seed)), dev)
    if ad.fit_data == "testa":
        return RefTeacher(ad, seed, np.concatenate(ad.fit_split(seed)), dev)
    return FIT.Teacher(ad.teacher_path(seed), dev)


# ── the shared test context ──────────────────────────────────────────────────

@torch.no_grad()
def map_logits(ad: ModelAdapter, net, ds, dev) -> torch.Tensor:
    """MAP logits of a dataset of (x, y[, row]) in row order, at the adapter's mc_batch, float32; under
    --gpus N each process runs its batches (rank_loader) and the logits arrive on the CPU."""
    ld, _ = ad.rank_loader(ds, ad.mc_batch)
    return torch.cat(ddp.rows([net(b[0].to(dev, non_blocking=True)).float() for b in ld]))


class Context:
    """The test loader at score_batch (built on first use; under --gpus N this process's batches, from test row row0),
    the stored MAP predictive, the reference's ids and labels, the MAP test logits. Set by the driver: flops (the FLOP
    table), ref (heads.reference on the device) and draws_np (the reference draws), ed_points (score.Scoring's per-row
    ED of S atoms per test batch), todo (the names of the methods it predicts)."""

    def __init__(self, ad: ModelAdapter, seed: int, dev, p_map: torch.Tensor, ids: np.ndarray, labels: np.ndarray):
        self.ad, self.seed, self.dev, self.p_map, self.ids, self.labels = ad, seed, dev, p_map, ids, labels
        self._loader, self._z, self.flops = None, None, None
        self.ref, self.draws_np, self.ed_points, self.todo = None, None, None, ()

    def _rank_loader(self) -> tuple:
        if self._loader is None:
            self._loader = self.ad.rank_loader(self.ad.test_set(self.seed), self.ad.score_batch)
        return self._loader

    @property
    def loader(self):
        return self._rank_loader()[0]

    @property
    def row0(self) -> int:
        """The first test row of the loader's batches (0 in one process)."""
        return self._rank_loader()[1]

    def z_test(self) -> torch.Tensor:
        """MAP test logits (float64, on the device) at mc_batch, checked against the stored map_probs to the tolerance
        of the reference's GPU type against this one (tolerance.probs_tol)."""
        if self._z is None:
            z = self.ad.map_logits(self.seed, "test")   # stored (the LLMs), else one MAP pass
            if z is None:
                z = map_logits(self.ad, self.ad.load_map(self.seed, self.dev), self.ad.test_images(self.seed), self.dev)
            z = z.to(self.dev).double()
            d = (heads.probs(self.ad.head, z) - self.p_map.to(self.dev).double()).abs().max().item()
            tol = TOL.probs_tol(self.ad.model, TOL.regime(TOL.file_gpu(self.ad.testref_path(self.seed)),
                TOL.device_gpu(self.dev)))
            if d > tol:
                raise RuntimeError(f"{self.ad.model} seed {self.seed}: test logits differ from map_probs by {d:.3g}")
            self._z = z
        return self._z


def stored_output(name: str, ctx: Context) -> Output:
    """ad.stored_predictive's rows matched to the reference's ids (ids None: already in test order,
    its labels checked); spec from the stored distribution, a point mass for a reports.POINT_METHODS method, else
    None."""
    d = ctx.ad.stored_predictive(ctx.seed, name)
    n = len(ctx.ids)
    if d["ids"] is None:
        if len(d["probs"]) != n or ("labels" in d and not np.array_equal(d["labels"], ctx.labels)):
            raise RuntimeError(f"{name}: {d['source']} holds {len(d['probs'])} rows / other labels than the reference")
        order = np.arange(n)
    else:
        pos = {int(q): i for i, q in enumerate(d["ids"])}
        order = np.array([pos.get(int(q), -1) for q in ctx.ids])
        if len(d["ids"]) != n or (order < 0).any():
            raise RuntimeError(f"{name}: {d['source']} covers {len(d['ids'])} ids, {int((order < 0).sum())} of the "
                f"reference's {n} missing")
    t = {k: torch.as_tensor(np.asarray(v)[order]).float() for k, v in d.items()
        if k in ("probs", "mi", "logit_mean", "logit_var", "alpha")}
    q = t["probs"]
    if "alpha" in t:
        spec = {"kind": "dirich", "alpha": t["alpha"], "probs": q}
    elif "logit_mean" in t and "logit_var" in t:
        spec = {"kind": "gauss", "mu": t["logit_mean"], "var": t["logit_var"]}
    else:
        spec = {"kind": "point", "probs": q} if name in reports.POINT_METHODS else None
    return Output(q, t.get("mi"), spec)


def clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}
