"""Point methods on the MAP network: map (the stored MAP predictive) and the LogitTransform family.

map_T (TempScale: z / T) and map_VS (VectorScale: w z + b) are LogitTransform members; each is fitted label-free to
the train teacher by full-batch L-BFGS. A new member, e.g. matrix scaling, defines init, apply, n_params and
optionally penalty. A member with a base twin method (cvp_T, cvp_VS, streamlining_T, streamlining_VS) maps the base's
fitted logit Gaussian instead (Gauss, apply_pair) and predicts through its readout; joint (streamlining_Tjoint,
streamlining_VSjoint) fits the base's logit-variance scale kappa with the map, on the kappa = 1 moments.
"""
import time
from types import MappingProxyType

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from cvp.evaluation import heads, names
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import fitting as FIT, provenance as PV, tolerance as TOL
from cvp.pipeline.adapters.base import SPLIT_SEED, ModelAdapter
from cvp.pipeline.methods.base import Labels, Method, Output, fit_path, load_fit
from cvp.sampling.counter_rng import STREAMS, rows_normal

CHUNK = 2 ** 25   # Gauss.kl: draws x rows x classes of one chunk of the sampled readout


class MapMethod(Method):
    name, outputs, needs = "map", ("map",), ("test_ref",)

    def predict(self, ad, seed, fit, ctx) -> dict:
        return {"map": Output(ctx.p_map, None, {"kind": "point", "probs": ctx.p_map})}


# ── the cached MAP logits and the teacher ─────────────────────────

@torch.no_grad()
def check_map(ad: ModelAdapter, net, seed: int, dev) -> float:
    """Max |head(net(x)) - map_probs| on the first test batch, to tolerance.probs_tol."""
    x, *_ = next(iter(ad.loader(ad.test_set(seed), ad.mc_batch)))
    with np.load(ad.testref_path(seed)) as z:
        stored = torch.as_tensor(z["map_probs"][:len(x)])
    d = (heads.probs(ad.head, net(x.to(dev))).cpu() - stored).abs().max().item()
    reg = TOL.regime(TOL.file_gpu(ad.testref_path(seed)), TOL.device_gpu(dev))
    tol = TOL.probs_tol(ad.model, reg)
    print(f"  MAP check: first test batch ({len(x)}) vs the stored map_probs: max |diff| {d:.3g} (tol {tol:g}, {reg})",
        flush=True)
    if d > tol:
        raise RuntimeError(f"{ad.model} seed {seed}: MAP forward differs from map_probs by {d:.3g} > {tol} ({reg})")
    return d


def pool_logits(ad: ModelAdapter, net, seed: int, ids: np.ndarray, dev) -> torch.Tensor:
    """MAP logits of the pool rows `ids`, in that order, float32."""
    zs, rows = [], []
    with torch.no_grad():
        for x, _, q in ad.loader(Subset(ad.pool(seed), ids.tolist()), ad.mc_batch):
            zs.append(net(x.to(dev, non_blocking=True)).float())
            rows.append(q.numpy())
    if not np.array_equal(np.concatenate(rows), ids):
        raise RuntimeError("the pool loader did not return the requested rows in order")
    return torch.cat(zs)


def teacher_f64(ad: ModelAdapter, seed: int, ids: np.ndarray, dev) -> torch.Tensor:
    """The train teacher's float64 mean predictive of the pool rows `ids` (map_t.teacher_f64)."""
    with np.load(ad.teacher_path(seed)) as tz:
        if not np.array_equal(tz["question_id"], np.arange(len(tz["question_id"]))):
            raise RuntimeError(f"{ad.teacher_path(seed).name}: ids are not the pool order")
        return torch.as_tensor(tz["probs_f64"][ids], device=dev)


def pool_z(ad: ModelAdapter, net, seed: int, ids: np.ndarray, dev) -> torch.Tensor:
    """MAP logits (float64) of the pool rows `ids`: the adapter's stored ones, else one MAP pass."""
    z = ad.map_logits(seed, "pool")
    return (z[ids].to(dev) if z is not None else pool_logits(ad, net, seed, ids, dev)).double()


class Gauss:
    """The cached logit moments [N, K] (float64) of a fitted twin as the input of a LogitTransform, read through the
    twin's readout: probit (its closed form) or the softmax mean over `draws` draws per row, fixed by the row's
    position row0 + i (counter_rng.rows_normal, fit stream), so a fit's objective is deterministic."""

    def __init__(self, mean, var, head: str, probit, draws: int, seed: int, row0: int = 0):
        self.mean, self.var, self.head, self.probit, self.draws, self.seed = mean, var, head, probit, draws, seed
        self.row0, self.shape, self.device = row0, mean.shape, mean.device

    def __getitem__(self, rows: slice) -> "Gauss":
        start = rows.start or 0
        return Gauss(self.mean[rows], self.var[rows], self.head, self.probit, self.draws, self.seed, self.row0 + start)

    @classmethod
    def cached(cls, base, ad: ModelAdapter, seed: int, ids: np.ndarray, dev, fit: dict | None) -> "Gauss":
        """The base method's twin with the scales of `fit` (None: kappa = 1) over the pool rows `ids` (in that order),
        its readout configured."""
        twin = base.fitted_twin(ad, seed, dev, fit, ad.fit_draws).eval()
        ds = FIT.cache_logits(twin, ad.loader(Subset(ad.pool(seed), ids.tolist()), ad.fit_batch), dev)
        if not np.array_equal(ds.tensors[2].numpy(), ids):
            raise RuntimeError("the pool loader did not return the requested rows in order")
        probit = ad.probit if ad.readout_kind() == "probit" else None
        return cls(ds.tensors[0].to(dev).double(), ds.tensors[1].to(dev).double(), ad.head, probit, ad.fit_draws, seed)

    def kl(self, member: "LogitTransform", target: torch.Tensor, params: list, grad: bool = False) -> torch.Tensor:
        """Mean KL(target || readout of member.apply_pair(params, rows)), by chunks of rows; grad: each chunk's
        backward into params."""
        n, k = self.shape
        rows = n if self.probit is not None else max(1, CHUNK // (self.draws * k))
        total = torch.zeros((), dtype=torch.float64, device=self.mean.device)
        for s in range(0, n, rows):
            e = min(n, s + rows)
            with torch.set_grad_enabled(grad):
                pair = member.apply_pair(params, ParamPair(self.mean[s:e], self.var[s:e]))
                if self.probit is not None:
                    q = self.probit(pair)
                else:
                    eps = rows_normal(self.row0 + s, e - s, 0, self.draws, k, self.draws, self.seed,
                        stream=STREAMS["fit"], device=self.mean.device, dtype=torch.float64)
                    q = heads.probs(self.head, pair.mean + pair.var.clamp_min(0).sqrt() * eps).mean(0)
                part = heads.kl_rows(self.head, target[s:e], q).sum() / n
            if grad:
                part.backward()
            total = total + part.detach()
        return total


def base_fit(base, ad: ModelAdapter, seed: int) -> dict:
    """The fit of a LogitTransform's base twin method; raises without its file."""
    fit = load_fit(ad, seed, base.fit_name(ad, seed))
    if fit is None:
        raise FileNotFoundError(f"{ad.model} seed {seed}: no fit of {base.name} (fit_{base.fit_name(ad, seed)}_seed"
            f"{seed}.pt); fit it first")
    return fit


# ── the logit-transform family ───────────────────────────────────────────────

class LogitTransform(Method):
    """One map of the MAP logits, fitted label-free to the train teacher (the objective label_nll: to the labels).

    The fit caches the MAP logits of the fit split (after the MAP check against map_probs; stored logits where the
    network loads elsewhere). One full-batch L-BFGS minimises the mean KL(teacher || head(apply(params, z))), plus
    penalty, over the fit rows and reports the holdout KL. The test predictive is head(apply(params, z_test)), with
    no MI. A member defines init (the parameters at the identity), apply and n_params, and optionally penalty, kl,
    lbfgs, heads and its fit file (record); solve is the one optimiser.
    """
    needs = ("teacher", "test_ref")
    fitted, cost_key = True, "map"   # one map of the MAP logits: MAP's cost
    lbfgs = MappingProxyType({"lr": 1.0, "max_iter": FIT.LBFGS_ITERS, "line_search_fn": "strong_wolfe"})

    def __init__(self, name: str, fit_n: int | None = None, base=None, joint: bool = False, warm: str | None = None):
        """base: None (the MAP logits) or a twin method whose fitted logit Gaussian the member maps (its cost); joint:
        the map and one logit-variance scale log_kappa (base's kappa = 1 moments, var -> kappa^2 var before the map)
        in one L-BFGS fit; warm: the afterwards method whose fit, with the base's kappa, starts that joint fit (else
        the identity map at kappa = 1)."""
        self.name, self.outputs, self.fit_n, self.base, self.joint, self.warm = name, (name,), fit_n, base, joint, warm
        self.log_kappa = None
        self.settings = {"lbfgs": dict(self.lbfgs), "budget": fit_n} | ({} if base is None else {"base": base.name,
            "joint": joint, "init": self.init_note()})
        if base is not None:
            self.cost_key = base.rules

    def init(self, k: int, dev) -> list:
        raise NotImplementedError

    def apply(self, params: list, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def n_params(self, k: int) -> int:
        raise NotImplementedError

    def penalty(self, params: list) -> torch.Tensor | None:
        return None

    def init_note(self) -> str:
        return f"warm start from the sequential fit ({self.warm})" if self.warm else "identity"

    def warm_start(self, ad: ModelAdapter, seed: int, dev) -> tuple[list, torch.Tensor]:
        """(The fitted parameters of `warm`, the base's fitted log kappa) on dev, float64."""
        fit = load_fit(ad, seed, self.warm)
        if fit is None:
            raise FileNotFoundError(f"{ad.model} seed {seed} {self.name}: no fit of {self.warm}; fit it first")
        log_kappa = base_fit(self.base, ad, seed)["state"]["log_T"].reshape(())
        return [torch.as_tensor(p).to(dev, torch.float64) for p in self.fitted_params(fit)], log_kappa.to(dev,
            torch.float64)

    def apply_pair(self, params: list, pair: ParamPair) -> ParamPair:
        """The map of a logit Gaussian with a diagonal covariance: mean apply(mean), variance a^2 var with a the
        slope of the (elementwise affine) map."""
        var = pair.var if self.log_kappa is None else pair.var * (2 * self.log_kappa).exp()
        a = self.apply(params, torch.ones_like(pair.mean)) - self.apply(params, torch.zeros_like(pair.mean))
        return ParamPair(self.apply(params, pair.mean), a ** 2 * var)

    def fitted_params(self, fit: dict) -> list:
        return fit["params"]

    def map_fields(self, params: list) -> dict:
        """The row fields of fitted parameters (a joint twin fit's map)."""
        return {}

    def kl(self, head: str, target: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return heads.teacher_kl(head, target, u)

    def kl_at(self, head: str, target: torch.Tensor, z, params: list, grad: bool = False) -> torch.Tensor:
        """The mean KL of the map of z (MAP logits, or a Gauss) at params; grad (a Gauss): backward per chunk."""
        if isinstance(z, Gauss):
            return z.kl(self, target, params, grad)
        return self.kl(head, target, self.apply(params, z))

    def loss(self, head: str, target, z, params) -> torch.Tensor:
        loss, pen = self.kl(head, target, self.apply(params, z)), self.penalty(params)
        return loss if pen is None else loss + pen

    def solve(self, head: str, target: torch.Tensor, z: torch.Tensor, start: tuple | None = None) -> tuple[list, int]:
        """The member's parameters minimising loss on (target, z) from init (start: from (parameters, log kappa)),
        and the L-BFGS iterations."""
        params = self.init(z.shape[1], z.device) if start is None else [p.clone().requires_grad_() for p in start[0]]
        if self.joint:   # apply_pair reads it; the iterate's state is the optimiser's
            self.log_kappa = (torch.zeros((), dtype=torch.float64, device=z.device) if start is None else
                start[1].clone()).requires_grad_()
        opt = torch.optim.LBFGS(params + ([self.log_kappa] if self.joint else []), **self.lbfgs)

        def closure():
            opt.zero_grad()
            if isinstance(z, Gauss):   # chunked: each chunk's backward inside kl_at
                loss, pen = self.kl_at(head, target, z, params, grad=True), self.penalty(params)
                if pen is not None:
                    pen.backward()
                return loss if pen is None else loss + pen.detach()
            loss = self.loss(head, target, z, params)
            loss.backward()
            return loss
        opt.step(closure)
        if self.joint:
            self.log_kappa = self.log_kappa.detach()
        return [p.detach() for p in params], int(opt.state[opt._params[0]]["n_iter"])

    def done(self, fit: dict) -> bool:
        """A stored fit that need not be refitted."""
        return True

    def fit(self, ad: ModelAdapter, seed: int, dev) -> dict | None:
        self.check_head(ad, "fit")
        ad = self.adapter(ad)
        prev = load_fit(ad, seed, self.name)
        if prev is not None and self.done(prev):
            print(f"{ad.model} seed {seed}: fit_{self.name}_seed{seed}.pt exists, skipping", flush=True)
            return None
        t0 = time.time()
        fit_ids, hold_ids = ad.fit_split(seed)
        ids = np.concatenate([fit_ids, hold_ids])
        if self.base is None:
            stored = ad.map_logits(seed, "pool") is not None
            net = None if stored else ad.load_map(seed, dev)
            d = None if stored else check_map(ad, net, seed, dev)
            z, logits = pool_z(ad, net, seed, ids, dev), "stored" if stored else "forward"
        else:
            fit = None if self.joint else base_fit(self.base, ad, seed)
            z, d = Gauss.cached(self.base, ad, seed, ids, dev, fit), None
            logits = "twin kappa = 1" if self.joint else f"twin {self.base.fit_name(ad, seed)}"
        labels = self.objective == "label_nll"
        target = Labels(ad, seed, ids, dev)(torch.as_tensor(ids)).double() if labels else teacher_f64(ad, seed, ids,
            dev)
        n = len(fit_ids)
        params, iters = self.solve(ad.head, target[:n], z[:n], self.warm_start(ad, seed, dev) if self.warm else None)
        src = {"teacher": "labels" if labels else ad.teacher_path(seed).name, "map_check_absdiff_max": d,
            "map_logits": logits}
        rec = self.record(ad, params, iters, target, z, n, len(hold_ids), dev, src) | self.fit_settings() | ({} if
            not self.joint else {"log_kappa": self.log_kappa.item()})
        rec["provenance"] = PV.record(f"methods.point.{type(self).__name__}", {"seed": seed, "split": SPLIT_SEED}, None,
            ({} if labels else {"teacher": ad.teacher_path(seed)}) | {"test_ref": ad.testref_path(seed),
            **PV.checkpoint(ad, seed)} | ({} if self.base is None else
            {"base_fit": fit_path(ad, seed, self.base.fit_name(ad, seed))}),
            {"teacher": ad.teacher_draws}, dict(self.settings) | {"fit_n": ad.fit_n, "n_fit": n,
            "n_holdout": len(hold_ids), "map_logits": src["map_logits"], "mc_batch": ad.mc_batch})
        print(f"  {self.name}: {iters} L-BFGS iterations, {self.summary(rec)} [{time.time() - t0:.0f}s]", flush=True)
        return rec

    def stats(self, head: str, params: list, target, z, n: int, n_hold: int) -> dict:
        """The fit and holdout KL at the optimum and at the identity."""
        ident = self.init(z.shape[1], z.device)
        with torch.no_grad():
            kl = lambda rows, p: self.kl_at(head, target[rows], z[rows], p).item()
            fit, hold = slice(0, n), slice(n, None)
            return {"fit_kl": kl(fit, params), "fit_kl_identity": kl(fit, ident), "holdout_kl": kl(hold, params),
                "holdout_kl_identity": kl(hold, ident), "n_fit": n, "n_holdout": n_hold}

    def record(self, ad, params, iters, target, z, n, n_hold, dev, src: dict) -> dict:
        """The fit file of a member without its own schema: the parameters, the iterations, the statistics, src (the
        teacher, the MAP check, where the logits came from)."""
        return {"params": [p.cpu() for p in params], "lbfgs_iters": iters, "n_params": self.n_params(z.shape[1]),
            "stats": self.stats(ad.head, params, target, z, n, n_hold)} | src

    def summary(self, rec: dict) -> str:
        return f"fit KL {rec['stats']['fit_kl']:.5g} (identity {rec['stats']['fit_kl_identity']:.5g})"

    def test_logits(self, fit: dict, ctx) -> torch.Tensor:
        return self.apply([p.to(ctx.dev) for p in fit["params"]], ctx.z_test())

    def predict(self, ad, seed, fit, ctx) -> dict:
        self.check_head(ad, "predict")
        if self.base is not None:   # the base's fitted twin, its logit moments mapped
            params = [torch.as_tensor(p) for p in self.fitted_params(fit)]
            extra = self.extra(fit) | {"fit_optimizer": "lbfgs", "fit_init": self.init_note()}
            if self.joint:
                self.log_kappa = torch.tensor(fit["log_kappa"], dtype=torch.float64)
                extra["kappa"] = float(np.exp(fit["log_kappa"]))
            twin_fit = None if self.joint else base_fit(self.base, ad, seed)
            return {self.name: self.base.output(ad, seed, ctx, twin_fit, (self, params), extra)}
        q = heads.probs(ad.head, self.test_logits(fit, ctx)).float().cpu()
        return {self.name: Output(q, None, {"kind": "point", "probs": q}, extra=self.extra(fit))}

    def extra(self, fit: dict) -> dict:   # an older fit file's stats carry old field names
        return {"lbfgs_iters": fit["lbfgs_iters"], **names.fields(fit["stats"])}

    def sig(self, fit):
        return None if fit is None else [fit["lbfgs_iters"]]


class TempScale(LogitTransform):
    """map_T: z / T with log T a float32 scalar from 0, L-BFGS lr 1, FIT.LBFGS_ITERS iterations, strong Wolfe; the
    test predictive is softmax(log map_probs / T) (the sigmoid head: z_test / T)."""

    def __init__(self, name: str = "map_T", fit_n: int | None = None, base=None, joint: bool = False,
            warm: str | None = None):
        super().__init__(name, fit_n, base, joint, warm)

    def init(self, k, dev):
        return [torch.zeros((), requires_grad=True, device=dev)]

    def apply(self, params, z):
        return z / params[0].exp()

    def n_params(self, k):
        return 1

    def fitted_params(self, fit):
        return [torch.tensor(np.log(fit["T"]), dtype=torch.float64)]

    def map_fields(self, params):
        return {"T": params[0].exp().item()}

    def record(self, ad, params, iters, target, z, n, n_hold, dev, src) -> dict:
        lt = params[0].item()
        at = lambda v: [torch.tensor(v, dtype=torch.float64, device=dev)]
        kl = lambda rows, p: self.kl_at(ad.head, target[rows], z[rows], p).item()
        fit, hold = slice(0, n), slice(n, None)
        with torch.no_grad():
            fit_kl = kl(fit, params)
            return {"T": float(np.exp(lt)), "fit_kl": fit_kl, "fit_kl_T1": kl(fit, at(0.0)),
                "holdout_kl": kl(hold, at(lt)), "holdout_kl_T1": kl(hold, at(0.0)), "n_fit": n, "n_holdout": n_hold,
                "lbfgs_iters_cap": FIT.LBFGS_ITERS, "protocol": "kl"} | src

    def summary(self, rec):
        return f"T {rec['T']:.4g}  fit KL {rec['fit_kl']:.5g} (T = 1: {rec['fit_kl_T1']:.5g})"

    def predict(self, ad, seed, fit, ctx) -> dict:
        if self.base is not None:
            return super().predict(ad, seed, fit, ctx)
        if fit["protocol"] == "lbfgs" or ad.head == "sigmoid":   # an adopted fine-tuned fit: its rows were scored on
            q = heads.probs(ad.head, ctx.z_test().float() / fit["T"]).cpu()   # the test logits; the sigmoid head
        else:                            # the KL fit and the adopted grid fits
            q = FIT.tempered(ctx.p_map, fit["T"])
        return {self.name: Output(q, None, {"kind": "point", "probs": q}, extra=self.extra(fit))}

    def extra(self, fit):   # an older fit file carries old field names
        return names.fields({k: v for k, v in fit.items() if k != "protocol"})

    def sig(self, fit):
        return None if fit is None else [fit["T"]]


class VectorScale(LogitTransform):
    """map_VS: w z + b in float64 from w = 1, b = 0, L-BFGS up to FIT.LBFGS_IT iterations; a fit that hits the cap
    raises, a joint fit's is kept and flagged (stats lbfgs_cap_hit, the row's fit_flags)."""
    lbfgs = MappingProxyType({"max_iter": FIT.LBFGS_IT, "tolerance_grad": FIT.GRAD_TOL, "tolerance_change": 0,
        "history_size": 50, "line_search_fn": "strong_wolfe"})

    def init(self, k, dev):
        w = torch.ones(k, dtype=torch.float64, device=dev, requires_grad=True)
        return [w, torch.zeros_like(w, requires_grad=True)]

    def apply(self, params, z):
        return params[0] * z + params[1]

    def n_params(self, k):
        return 2 * k

    def fitted_params(self, fit):
        return [fit["w"], fit["b"]]

    def map_fields(self, params):
        w, b = params
        return {"w_mean": w.mean().item(), "w_min": w.min().item(), "w_max": w.max().item(),
            "b_absmax": b.abs().max().item()}

    def kl(self, head, target, u):
        """Mean KL(target || predictive of u = w z + b) (xlogy: 0 log 0 = 0)."""
        if head == "sigmoid":
            return (torch.special.xlogy(target, target) + torch.special.xlogy(1 - target, 1 - target)
                - target * F.logsigmoid(u) - (1 - target) * F.logsigmoid(-u)).sum(-1).mean()
        return (torch.special.xlogy(target, target) - target * torch.log_softmax(u, -1)).sum(-1).mean()

    def done(self, fit):
        return fit["lbfgs_iters"] < FIT.LBFGS_IT or self.joint

    def record(self, ad, params, iters, target, z, n, n_hold, dev, src) -> dict:
        w, b = params
        ones, zeros = torch.ones_like(w), torch.zeros_like(b)
        kl = lambda t, u, p: self.kl_at(ad.head, t, u, p).item()
        with torch.no_grad():
            stats = {"fit_kl": kl(target[:n], z[:n], params), "fit_kl_map": kl(target[:n], z[:n], [ones, zeros]),
                "holdout_kl": kl(target[n:], z[n:], params), "holdout_kl_map": kl(target[n:], z[n:], [ones, zeros]),
                "n_fit": n, "n_holdout": n_hold, "lbfgs_iters": iters, "lbfgs_cap": FIT.LBFGS_IT,
                "n_params": self.n_params(len(w)), **self.map_fields(params), "teacher": src["teacher"],
                "map_check_absdiff_max": src["map_check_absdiff_max"], "head": ad.head, "map_logits": src["map_logits"],
                "lbfgs_cap_hit": iters >= FIT.LBFGS_IT}
        if iters >= FIT.LBFGS_IT and not self.joint:
            raise RuntimeError(f"{ad.model}: L-BFGS hit its cap of {FIT.LBFGS_IT} iterations")
        return {"w": w.cpu(), "b": b.cpu(), "lbfgs_iters": iters, "stats": stats}

    def summary(self, rec):
        s = rec["stats"]
        return f"fit KL {s['fit_kl']:.5f} (MAP {s['fit_kl_map']:.5f}), holdout KL {s['holdout_kl']:.5f}"

    def test_logits(self, fit, ctx):
        return fit["w"].to(ctx.dev) * ctx.z_test() + fit["b"].to(ctx.dev)

    def extra(self, fit):   # an older fit file's stats carry old field names
        stats = names.fields(fit.get("stats", {}))
        return {"lbfgs_iters": fit["lbfgs_iters"], **stats} | ({"fit_flags": ["hit L-BFGS cap"]} if
            stats.get("lbfgs_cap_hit") else {})
