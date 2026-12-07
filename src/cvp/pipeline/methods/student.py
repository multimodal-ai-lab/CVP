"""Distilled students (bdk / ledd / pend2) on a copy of the adapter's student network; all train LoRA adapters.

StudentMethod holds the kinds and the fit protocol (see its docstring). The fit data are in data(), the objective in
make_student.
"""
import copy
import math
from pathlib import Path
from types import MappingProxyType

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Subset

from cvp.evaluation import heads, reports
from cvp.pipeline import config, fitting as FIT
from cvp.pipeline.adapters.base import HOLDOUT, ModelAdapter
from cvp.pipeline.methods import student_models as ST
from cvp.pipeline.methods.base import Method, Output, load_fit
from cvp.sampling import ddp
from cvp.sampling.counter_rng import STREAMS

STUDENT_KIND = {"ledd": "gauss_ledd_norm", "pend2": "dirichlet_official"}   # the softmax / choice heads' Student;
#                                                                               sigmoid ledd: student_models.SigmoidLEDD
HEADS = {"bdk": reports.HEADS, "ledd": reports.HEADS, "pend2": ("softmax", "choice")}   # Proxy-EnD2: no sigmoid version
PROXY_MKL = "mkl_official"   # the pend2 fits' target statistic (protocol["proxy_mkl"]; earlier fits read the MI)


def make_student(ad: ModelAdapter, method: str, net: nn.Module, teacher, dev):
    """LoRA (+ the L-EDD head / the Proxy-EnD2 Dirichlet) on a copy of the student network (the
    head: ad.head_attr, a dotted path inside it); (model, loss(batch), the Student or None). The fit objective: bdk the
    soft-target CE to the teacher (sigmoid: the per-answer BCE summed over answers, the VQA specs' mean_loss), ledd /
    pend2 their Student's loss. teacher None: a student for predict only (no fit target is read)."""
    net = copy.deepcopy(net)
    ST.inject_lora(net, ad.lora_patterns, FIT.RANK, 1.0)
    net.log_T = nn.Parameter(torch.zeros(1, device=dev), requires_grad=False)   # only for calibrate's T printout
    if method == "bdk":
        def loss(batch):
            x, _, ids = batch
            if ad.head == "sigmoid":
                return heads.teacher_ce("sigmoid", torch.sigmoid(net(x.to(dev))), teacher(ids))
            return -(teacher(ids) * F.log_softmax(net(x.to(dev)), -1)).sum(-1).mean()
        return net, loss, None
    parent, _, attr = ad.head_attr.rpartition(".")
    src = None if teacher is None else str(teacher.path)
    if ad.head == "sigmoid":
        if method != "ledd":
            raise NotImplementedError(f"{ad.model} {method}: the sigmoid head has the L-EDD student only")
        student = ST.SigmoidLEDD(net.get_submodule(parent), net, attr, ad.n_classes, teacher, src, "probs", dev)
    else:
        student = ST.Student(STUDENT_KIND[method], net.get_submodule(parent), net, attr, ad.n_classes, teacher, src,
            "probs", dev)
    student.noise = config.NOISE
    if method == "ledd":
        student.head.student_std = FIT.ScaledLinear(student.head.student_std, FIT.HEAD_LR_MULT)

    def loss(batch):
        x, _, ids = batch
        return student.loss(x.to(dev), ids, True).mean()
    return net, loss, student


@torch.no_grad()
def student_outputs(net, student, loader, dev, head: str, row0: int = 0) -> dict:
    """Every output of a student on the test set in one pass, float32 on CPU (bdk: the head's predictive,
    heads.probs); the loader's first row is row0 (under --gpus N: this process's batches, Context.row0, and every
    process gets every row)."""
    if student is not None:
        student.reset()
        student.row = row0
    acc = {}
    for x, *_ in loader:
        x = x.to(dev, non_blocking=True)
        out = {"probs": heads.probs(head, net(x))} if student is None else student.outputs(x)
        for k, v in out.items():
            acc.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(ddp.rows(v)) for k, v in acc.items()}


class StudentMethod(Method):
    """A distilled student on a copy of the adapter's student_net; all three kinds train LoRA adapters.

        bdk     LoRA (rank FIT.RANK on the adapter's lora_patterns), soft-target CE to the teacher; a point mass
        ledd    L-EDD: LoRA plus a log-variance head (lr x FIT.HEAD_LR_MULT); Gaussian logits
        pend2   Proxy-EnD2 on the teacher's mkl_official: alpha = exp(z) + 1; a Dirichlet; softmax / choice heads

    The fit grids FIT.LORA_LRS on seed 0 with ladder extensions past an edge winner; later seeds use the seed-0
    winner (fitting.grid_fit). A budget method (_n<N>) grids its own lr on seed 0 (later seeds: that N's seed-0 winner), with the cap x pool / N. A stored
    method (ad.stored_methods) predicts from its saved weights where they exist (ad.stored_fit), else the driver reads
    its saved predictive. predict reads no teacher, so every fit scores on a view.
    """
    needs = ("teacher",)
    lr, rules, rank = None, None, FIT.RANK
    streams = MappingProxyType({"student": STREAMS["student"]})

    def __init__(self, name: str, kind: str, fit_n: int | None = None):
        if kind not in HEADS:
            raise ValueError(f"student {kind!r}")
        self.name, self.kind, self.outputs, self.fitted, self.fit_n = name, kind, (name,), True, fit_n
        self.label_fit = kind == "bdk"   # L-EDD and Proxy-EnD2 distil the teacher's spread
        self.kl_stop = kind != "pend2"   # Proxy-EnD2's Dirichlet loss has no KL form (it can be negative)
        self.heads = self.fit_heads = HEADS[kind]
        self.settings = {"kind": STUDENT_KIND.get(kind, "bdk"), "rank": FIT.RANK, "lrs": FIT.LORA_LRS, "budget": fit_n}

    def scales_name(self, ad):
        return None

    def cap(self, ad: ModelAdapter) -> int:   # a budget method: its stem's cap x pool / N
        return self.budget_cap(ad, ad.epoch_caps.get(self.plain(), FIT.LORA_EPOCHS))

    def fit_name(self, ad: ModelAdapter, seed: int) -> str:
        """A budget pend2's file carries the tag _pf (the official statistic); every other the name."""
        return f"{self.name}_pf" if self.kind == "pend2" and self.fit_n is not None else self.name

    def other_protocol(self, ad: ModelAdapter, seed: int, fit: dict | None) -> str | None:
        """A budget method's file of another epoch cap or fit size, a seed-0 file without an lr grid (one lr: the
        stem's), or a later seed's file at another lr than this N's seed-0 winner; ad: the method's adapter."""
        if self.fit_n is None or fit is None:
            return None
        want = {"max_epochs": self.cap(ad), "fit_images": round((1 - HOLDOUT) * self.fit_n)}
        got = {"max_epochs": fit["grid"][fit["lr"]]["max_epochs"], "fit_images": fit.get("fit_images")}
        bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
        if seed == 0 and len(fit["grid"]) < 2:
            bad["lr grid"] = (sorted(fit["grid"]), "a seed-0 grid")
        elif seed != 0 and (s0 := load_fit(ad, 0, self.fit_name(ad, 0))) is not None and fit["lr"] != s0["lr"]:
            bad["lr"] = (fit["lr"], s0["lr"])
        return f"{self.fit_name(ad, seed)}: another protocol {bad}" if bad else None

    @property
    def cost_key(self) -> str:
        return self.kind

    def protocol(self, ad) -> dict:
        return {"proxy_mkl": PROXY_MKL} if self.kind == "pend2" else {}

    def check_prev(self, prev) -> None:   # a budget pend2 file is _pf by name (fit_name)
        if self.kind == "pend2" and prev is not None and self.fit_n is None and \
                prev.get("protocol", {}).get("proxy_mkl") != PROXY_MKL:
            raise RuntimeError("a pend2 fit file fitted on a teacher whose `mkl` is the MI: move it aside (e.g. to "
                "<its name>_mi_teacher.pt) before the refit")

    def sig(self, fit: dict | None) -> list | None:
        """A saved fit of a stored method (ad.stored_fit): its weights' file."""
        if fit is not None and "stored_state" in fit:
            return ["stored_state", fit["stored_state"]]
        return super().sig(fit)

    def fit(self, ad, seed, dev) -> dict | None:
        return FIT.grid_fit(self, ad, seed, dev)

    def data(self, ad: ModelAdapter, seed: int, dev) -> tuple:
        pool = ad.pool(seed)
        fit_ids, hold_ids = ad.fit_split(seed)
        return (ad.loader(Subset(pool, fit_ids.tolist()), ad.fit_batch, shuffle=True, seed=seed),
            ad.loader(Subset(pool, hold_ids.tolist()), ad.fit_batch), ad.student_net(seed, dev))

    def fit_one(self, ad: ModelAdapter, lr: float, seed: int, dev, teacher, data) -> tuple[dict, dict]:
        """One lr's fit; a non-finite training loss at this lr is a diverged grid rung (holdout nan, no state), which
        fitting.grid_fit records and never picks."""
        net, loss, _ = make_student(ad, self.kind, data[2], teacher, dev)
        n_par = sum(p.numel() for p in net.parameters() if p.requires_grad)
        try:
            short, long = FIT.teacher_ce_names(ad.head) if self.kind == "bdk" else \
                ("loss", f"the {self.name} student's distillation loss to the teacher")
            rec = FIT.calibrate(net, data[0], FIT.objective(lambda _m, b: loss(b), "student parameters", short, long),
                self.cfg(ad, lr, self.cap(ad), dev, seed),
                es_loader=data[1])
        except FloatingPointError as e:
            print(f"  {self.name} lr {lr:g}: {e}", flush=True)
            rec = {"best_holdout_nll": math.nan, "best_epoch": None, "stopped_epoch": None,
                "max_epochs": self.cap(ad), "hit_epoch_cap": False}
            return rec | {"lr": lr, "n_trainable": n_par, "best_at_first_check": False}, None
        return FIT.grid_record(rec, lr, n_par), FIT.student_state(net, self.kind)

    def predict(self, ad, seed, fit, ctx) -> dict:
        self.check_head(ad, "predict")
        dev = ctx.dev
        net, _, student = make_student(ad, self.kind, ad.student_net(seed, dev), None, dev)
        ST.load_student_state(self.kind, net, fit["state"], dev)
        out = student_outputs(net.eval(), student, ctx.loader, dev, ad.head, ctx.row0)
        if self.kind == "bdk":
            spec, mi = {"kind": "point", "probs": out["probs"]}, None
        elif self.kind == "ledd":
            spec, mi = {"kind": "gauss", "mu": out["logit_mean"], "var": out["logit_var"]}, out["mi"]
        else:
            spec, mi = {"kind": "dirich", "alpha": out["alpha"], "probs": out["probs"]}, out["mi"]
        extra = FIT.grid_extra(fit) if "stored_state" not in fit else {"fit_file": Path(fit["stored_state"]).name,
            "stored_state": fit["stored_state"]}
        return {self.name: Output(out["probs"], mi, spec, extra=extra)}
