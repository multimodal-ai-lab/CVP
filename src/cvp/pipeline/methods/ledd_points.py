"""L-EDD with learned points: the trained L-EDD student, frozen, read out at S learned eps points shared by all inputs.

    h_ledd2mc_at<i>_S<s>_c<j>_frozen[_elr<x>][_acc<k>]
        at<i>   the model's logit site (the index of its h_cvp2mc logit rows); the student has no other site
        S<s>    the points z_k = mu(x) + sigma(x) * eps_k of the student's logit Gaussian N(mu, sigma^2)
        c<j>    fixed set j's start points (hybrid.fixed_set: N(0, 1)), trained

The predictive is the mean of the head's link (softmax, or sigmoid on the VQA heads) over the S points. LeddPoints is
hybrid_cache.HeadCacheHybrid on the cache of write_cache: one pass of the student over the pool's fit and holdout
rows and the test set, its logit mean and variance in ledd_logits_seed<N>.npz beside the report (written at the
first fit). The suffix after the logits is the identity and draws no weights. The fit is the frozen CVP++ fit's
(HybridMethod: the KL to the train teacher, eps lr hybrid.EPS_LR, holdout early stopping); its record adds
start_holdout, the holdout loss at the start points. cost: L-EDD's FLOP entry.

    a = LeddPoints("h_ledd2mc_at73_S128_c0_frozen")
"""
import contextlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset

from cvp.evaluation import names as NM
from cvp.pipeline import fitting as FIT
from cvp.pipeline.methods import hybrid as H, hybrid_cache as HC, student as SM, student_models as ST
from cvp.pipeline.methods.base import Method, fit_path
from cvp.pipeline.split import PLANS

STUDY = "ledd2mc"   # the study's name word (names.HYBRID)


def cache_path(ad, seed: int) -> Path:
    return ad.dir() / f"ledd_logits_seed{seed}.npz"


@torch.no_grad()
def write_cache(ad, seed: int, dev) -> Path:
    """Write cache_path: the student's logit mean and variance on the pool's fit and holdout rows (pool_rows, in that
    order) and on the test set, its test predictive (test_probs, student_models.EVAL_DRAWS draws), float32, and the
    source of its weights (score.method_fit: the fit file or the stored weights). Raises without the weights."""
    from cvp.pipeline import score as SC
    skip, fit = SC.method_fit(ad, seed, SM.StudentMethod("ledd", "ledd"))
    if skip is not None or "state" not in fit:
        raise FileNotFoundError(f"{ad.model} seed {seed}: no L-EDD student weights ({skip or fit})")
    net, _, student = SM.make_student(ad, "ledd", ad.student_net(seed, dev), None, dev)
    ST.load_student_state("ledd", net, fit["state"], dev)
    rows = np.concatenate(ad.fit_split(seed))
    pool = SM.student_outputs(net.eval(), student, ad.loader(Subset(ad.pool(seed), rows.tolist()), ad.score_batch),
        dev, ad.head)
    test = SM.student_outputs(net, student, ad.loader(ad.test_set(seed), ad.score_batch), dev, ad.head)
    path = cache_path(ad, seed)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, pool_rows=rows, pool_mean=pool["logit_mean"].numpy(), pool_var=pool["logit_var"].numpy(),
            test_mean=test["logit_mean"].numpy(), test_var=test["logit_var"].numpy(),
            test_probs=test["probs"].numpy(), source=np.array(fit.get("stored_state", fit_path(ad, seed, "ledd").name)))
    os.replace(tmp, path)
    print(f"  {ad.model} seed {seed}: L-EDD logit moments of {len(rows)} pool and {len(test['probs'])} test rows -> "
        f"{path.name}", flush=True)
    return path


class NoDraws:
    """The sampler of a suffix without weights: seed and draw do nothing."""

    def seed(self, key: int) -> None:
        pass

    def draw(self):
        return contextlib.nullcontext()


class LeddPoints(HC.HeadCacheHybrid):
    """h_ledd2mc_at<i>_S<s>_c<j>_frozen (module docstring): the cvp2mc plan at the logit site, its pair the student's
    cached logit moments, its suffix the identity."""

    def __init__(self, name: str):
        m = NM.HYBRID.fullmatch(name)
        if m is None or m["study"] != STUDY or m["frozen"] is None:
            raise ValueError(f"method {name!r}: not h_{STUDY}_at<i>_S<s>_c<j>_frozen[_elr<x>][_acc<k>]")
        super().__init__(name.replace(f"h_{STUDY}_", "h_cvp2mc_", 1))
        self.name, self.outputs, self.study, self.cost_key = name, (name,), "ledd_to_mc", "ledd"
        self.settings = dict(self.settings) | {"plan": self.study, "rules": None, "scales": None, "student": "ledd"}

    cost = Method.cost

    def plan(self):
        return PLANS["cvp_to_mc"](self.site, self.s)

    def cache_path(self, ad, seed: int) -> Path:
        return cache_path(ad, seed)

    def arrays(self, ad, seed: int, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(logit mean, logit variance) [N, K] of the split's cached rows."""
        z = self.cache(ad, seed)
        return torch.as_tensor(z[f"{split}_mean"]), torch.as_tensor(z[f"{split}_var"])

    def parts(self, ad, seed: int, dev) -> H.Parts:
        if self._parts is None or self._parts[0] != (seed, dev):
            split = HC.CacheSplit([self.site], ["logits"], nn.Identity())
            self._parts = ((seed, dev), H.Parts(HC.NoScales(), split, NoDraws(), {}))
        return self._parts[1]

    def data(self, ad, seed: int, dev) -> tuple:
        if not cache_path(ad, seed).exists():
            write_cache(ad, seed, dev)
        return super().data(ad, seed, dev)

    def frozen_cache(self, ad, seed: int, dev, pool, fit_ids, hold_ids) -> tuple:
        """The cached pool rows, fit rows first; raises when the cache holds other rows than the fit split."""
        rows = np.concatenate([fit_ids, hold_ids])
        if not np.array_equal(self.cache(ad, seed)["pool_rows"], rows):
            raise RuntimeError(f"{cache_path(ad, seed)}: its pool rows are not the fit split's")
        m, v = self.arrays(ad, seed, "pool")
        return m.float(), v.float(), torch.as_tensor(rows), None

    def fit_one(self, ad, lr: float, seed: int, dev, teacher, data) -> tuple[dict, dict]:
        """HybridMethod's fit; its record adds start_holdout, the holdout loss at the start points."""
        p, units = self.parts(ad, seed, dev), list(next(iter(data[1]))[0].shape[1:])
        self.teacher = teacher
        with torch.no_grad():
            start = FIT._holdout_nll(self.hybrid(p, units, dev, lr), data[1], self.loss(ad, p, seed, dev, units),
                str(dev))
        rec, state = super().fit_one(ad, lr, seed, dev, teacher, data)
        return rec | {"start_holdout": start}, state
