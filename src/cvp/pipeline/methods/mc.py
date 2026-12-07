"""The calibrated MC-m family: mc<m>_T and mc<m>_alpha, m forward passes per test input.

MCMethod holds the outputs and the fits; DrawGroup shares the draws of the MC methods of one run (see their docstrings).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch.utils.data import Subset

from cvp.evaluation import fidelity, heads
from cvp.pipeline import (
    capture,
    capture_files as CF,
    config,
    energy as ED,
    fitting as FIT,
    provenance as PV,
    tolerance as TOL,
)
from cvp.pipeline.adapters.base import SPLIT_SEED, ModelAdapter
from cvp.pipeline.config import (
    CURVE_STREAM as TEST_STREAM,
    FIT_REST_STREAM,
    FIT_STREAM,
    HOLD_STREAM,
    SEED_STRIDE,
    batch_seed,
    noise_tag,
)
from cvp.pipeline.methods.base import Method, Output, load_fit
from cvp.pipeline.methods.point import check_map, teacher_f64
from cvp.sampling import ddp

M_VALUES        = (1, 2, 3, 4, 8, 16)   # the mc_t group's m
TEST_DRAWS      = 16                 # test draws at alpha = 1, all used: 16 // m disjoint m-draw blocks per mc<m> / T
ALPHA_BLOCKS    = {1: 4, 2: 4, 3: 3, 4: 2, 8: 2, 16: 1}   # m-draw blocks per mc<m>_alpha (own draws at its alpha):
#                  4 / 8 / 9 / 8 / 16 / 16 draws (61 in all)
ALPHA_FIT_N     = 5000               # fit rows of the alpha search (seeded subset of the fit split)
ALPHA_SUBSET_SEED = 0
ALPHA_BOUNDS    = (0.25, 4.0)        # first bracket of the alpha search
ALPHA_XATOL     = 0.01               # absolute tolerance on log alpha
ALPHA_MAXITER   = 40                 # Brent iterations per bracket
ALPHA_WIDEN     = 4.0                # an optimum at a bound: search past it by this factor
ALPHA_MAX_WIDEN = 2                  # at most this many widenings (then at_bound = True)
CALIB_OF = {None: "none", "T": "T", "alpha": "alpha"}


def n_blocks(m: int, calib: str | None = None) -> int:
    return ALPHA_BLOCKS[m] if calib == "alpha" else TEST_DRAWS // m


def blocks(m: int, calib: str | None = None) -> list[tuple[int, int]]:
    return [(g * m, (g + 1) * m) for g in range(n_blocks(m, calib))]


def log_mix(z: torch.Tensor, t) -> torch.Tensor:
    """log mean_k softmax(z_k / t) [B, K] (float64) of the logits z [m, B, K]."""
    return torch.logsumexp(F.log_softmax(z.double() / t, -1), 0) - math.log(len(z))


def mix_kl(target: torch.Tensor, z: torch.Tensor, t=1.0, head: str = "softmax") -> torch.Tensor:
    """Per row KL(target || mean_k softmax(z_k / t)) [B], float64; the sigmoid head: the Bernoulli KL of
    mean_k sigmoid(z_k / t), summed over answers."""
    if head == "sigmoid":
        return fidelity.bern_kl(target, torch.sigmoid(z.double() / t).mean(0))
    return (target * (target.clamp_min(1e-300).log() - log_mix(z, t))).sum(-1)


def fit_T(z_fit, z_hold, t_fit, t_hold, dev, head: str = "softmax") -> dict:
    """log T by L-BFGS from 0 on the mean fit-row KL(teacher || mean_k head(z_k / T))."""
    kl = lambda z, t, log_t: mix_kl(t, z, log_t.exp(), head).mean()
    lt, fit_kl = FIT._fit_scalar(lambda log_t: kl(z_fit, t_fit, log_t), dev)
    at = lambda v: torch.tensor(v, dtype=torch.float64, device=dev)
    with torch.no_grad():
        return {"T": float(np.exp(lt)), "fit_kl": fit_kl, "fit_kl_T1": kl(z_fit, t_fit, at(0.0)).item(),
            "holdout_kl": kl(z_hold, t_hold, at(lt)).item(), "holdout_kl_T1": kl(z_hold, t_hold, at(0.0)).item(),
            "n_fit": z_fit.shape[1], "n_holdout": z_hold.shape[1], "lbfgs_iters_cap": FIT.LBFGS_ITERS}


def alpha_search(kl_of) -> dict:
    """Bounded Brent on log alpha, widened past a bound the optimum sits at; alpha = 1 too."""
    evals = {}

    def f(la: float) -> float:
        la = float(la)
        if la not in evals:
            t0 = time.time()
            evals[la] = kl_of(math.exp(la))
            print(f"    alpha {math.exp(la):.4f}: fit KL {evals[la]:.6g}  [{time.time() - t0:.0f}s, eval "
                f"{len(evals)}]", flush=True)
        return evals[la]

    lo, hi = (math.log(b) for b in ALPHA_BOUNDS)
    widened, side = 0, None
    while True:
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded",
            options={"xatol": ALPHA_XATOL, "maxiter": ALPHA_MAXITER})
        at_lo = r.x - lo < 2 * ALPHA_XATOL and side != "hi"
        at_hi = hi - r.x < 2 * ALPHA_XATOL and side != "lo"
        if not (at_lo or at_hi) or widened == ALPHA_MAX_WIDEN:
            break
        widened, side, w = widened + 1, "lo" if at_lo else "hi", math.log(ALPHA_WIDEN)
        lo, hi = (lo - w, lo + 4 * ALPHA_XATOL) if at_lo else (hi - 4 * ALPHA_XATOL, hi + w)
    kl1 = f(0.0)
    la = min(evals, key=evals.get)
    return {"alpha": math.exp(la), "log_alpha": la, "fit_kl": evals[la], "fit_kl_alpha1": kl1,
        "n_evals": len(evals), "evals": [[math.exp(k), v] for k, v in sorted(evals.items())],
        "bounds": [math.exp(lo), math.exp(hi)], "widened": widened, "at_bound": bool(at_lo or at_hi),
        "xatol_log_alpha": ALPHA_XATOL}


@torch.no_grad()
def draw_logits(net, sampler, x, seed: int, n: int, dev) -> torch.Tensor:
    """[n, B, K] float32 logits of n weight draws on the batch x, the noise seeded `seed`."""
    capture.seed_draws(sampler, seed)
    x = x.to(dev, non_blocking=True)
    out = []
    for _ in range(n):
        with sampler.draw():
            out.append(net(x).float())
    return torch.stack(out)


@torch.no_grad()
def pool_logits(net, sampler, batches: list, stream: int, n: int, dev) -> torch.Tensor:
    return torch.cat([draw_logits(net, sampler, x, batch_seed(stream, i), n, dev) for i, x in enumerate(batches)], 1)


@torch.no_grad()
def pool_kl(net, sampler, batches: list, target, stream: int, m: int, alpha: float, dev,
        head: str = "softmax") -> float:
    """Mean KL(target || MC-m predictive) over the pool batches at posterior scale alpha (common random numbers)."""
    sampler.set_alpha(alpha)
    try:
        tot, a = 0.0, 0
        for i, x in enumerate(batches):
            z = draw_logits(net, sampler, x, batch_seed(stream, i), m, dev)
            tot += mix_kl(target[a:a + z.shape[1]], z, head=head).sum().item()
            a += z.shape[1]
    finally:
        sampler.set_alpha(1.0)
    if a != len(target):
        raise RuntimeError(f"pool batches hold {a} rows, the target {len(target)}")
    return tot / a


def pool_batches(ad: ModelAdapter, seed: int, ids: np.ndarray) -> list:
    xs, rows = [], []
    for x, _, q in ad.loader(Subset(ad.pool(seed), ids.tolist()), ad.mc_batch):
        xs.append(x)
        rows.append(q.numpy())
    if not np.array_equal(np.concatenate(rows), ids):
        raise RuntimeError("the pool loader did not return the requested rows in order")
    return xs


def alpha_rows(n_fit: int) -> np.ndarray:
    return np.sort(np.random.default_rng(ALPHA_SUBSET_SEED).permutation(n_fit)[:ALPHA_FIT_N])


@torch.no_grad()
def block_out(head: str, z: torch.Tensor, t: float = 1.0):
    """(draw probabilities [m, B, K], predictive [B, K], MI [B] or None for m = 1) of one block's logits z [m, B, K]
    at logit temperature t, float32; the draws summed in order, as capture's MC-m curve (t = 1 repeats it bit for
    bit)."""
    acc = h = 0.0
    ps = []
    for zk in z:
        p = heads.probs(head, zk / t)
        acc, h = acc + p, h + heads.entropy(head, p)
        ps.append(p)
    q = acc / len(z)
    return torch.stack(ps), q, None if len(z) == 1 else heads.entropy(head, q) - h / len(z)


def within(m: int) -> str:
    """ED.rel_ed's W_q of an m-draw block: the U-statistic, the V-statistic (0) for one draw."""
    return "v" if m == 1 else "u"


class Blocks:
    """Per (output, block): the per-example record and the per-example ED, gathered batch by batch (only these
    per-example values stay, never the draws)."""

    def __init__(self, head: str):
        self.head, self.rec, self.ed = head, {}, {}

    def add(self, name: str, g: int, z: torch.Tensor, t: float, ref_b: dict, tt: torch.Tensor, w_t: dict,
            top: torch.Tensor | None = None) -> None:
        """top: the sigmoid head's top answers [B, TOP_K]; its draws enter the ED in the Bernoulli embedding (tt is
        embedded already, as in ED.sigmoid_ed)."""
        ps, q, mi = block_out(self.head, z, t)
        for k, v in heads.per_example(self.head, q, mi, ref_b).items():
            self.rec.setdefault((name, g), {}).setdefault(k, []).append(v)
        qd = ps.transpose(0, 1)
        if top is not None:
            qd = heads.bernoulli_embedding(qd.gather(-1, top[:, None].expand(-1, qd.shape[1], -1)))
        for geom in ED.GEOMS:
            self.ed.setdefault((name, g), {}).setdefault(geom, []).append(
                ED.rel_ed(qd, tt, w_t[geom], geom, within(len(z))).cpu())

    def gather(self) -> None:
        """Every process's batches in rank order, on every process (ddp.gather); unchanged in one process."""
        for d in (self.rec, self.ed):
            parts = ddp.gather(d)
            for key, fields in d.items():
                for f in fields:
                    fields[f] = [v for part in parts for v in part[key][f]]

    def block(self, name: str, g: int) -> dict:
        """{"record": {field: array}, "ed": {geom: per-example ED}} of one block (an Output's blocks entry)."""
        return {"record": {k: np.concatenate(v) for k, v in self.rec[(name, g)].items()},
            "ed": {geom: torch.cat(v) for geom, v in self.ed[(name, g)].items()}}


def network(ad: ModelAdapter, seed: int, dev):
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    check_map(ad, net, seed, dev)
    return net, sampler


def fit_rows(ad: ModelAdapter, seed: int, dev) -> tuple:
    """(fit ids ordered (alpha rows, the rest), holdout ids, the alpha rows' count, teacher f64 of the fit rows, of the
    holdout rows, the fit records' common fields)."""
    fit_ids, hold_ids = ad.fit_split(seed)
    sub = alpha_rows(len(fit_ids))
    rest = np.setdiff1d(np.arange(len(fit_ids)), sub)
    fit_ids = fit_ids[np.concatenate([sub, rest])]
    target = teacher_f64(ad, seed, np.concatenate([fit_ids, hold_ids]), dev)
    base = {"protocol": "kl", "teacher": ad.teacher_path(seed).name, "streams": {"fit": FIT_STREAM,
        "fit_rest": FIT_REST_STREAM, "holdout": HOLD_STREAM}, "seed_rule": f"stream * {SEED_STRIDE} + batch "
        f"index at mc_batch {ad.mc_batch}", "alpha_fit_n": len(sub), "alpha_subset_seed": ALPHA_SUBSET_SEED,
        "noise": config.NOISE, "gpu": TOL.device_gpu(dev), "seed": seed}
    base["provenance"] = PV.record("methods.mc", {"seed": seed, "split": SPLIT_SEED, "alpha_subset": ALPHA_SUBSET_SEED},
        base["streams"], {"teacher": ad.teacher_path(seed), "test_ref": ad.testref_path(seed), **PV.checkpoint(ad, seed)},
        {"teacher": ad.teacher_draws}, {"batch": ad.mc_batch, "seed_rule": base["seed_rule"], "alpha_fit_n": len(sub),
        "n_fit": len(fit_ids), "n_holdout": len(hold_ids), "sampler_rng": config.sampler_rng()})
    return fit_ids, hold_ids, len(sub), target[:len(fit_ids)], target[len(fit_ids):], base


class DrawGroup:
    """The MC methods of one driver run (methods.resolve links them; a method built alone is its own group).

    Within a (model, seed) they share the T fits of every mc<m>_T without a fit file on one pool cache (fit_T): the
    pool is drawn once at the largest m, and m reads the first m draws. They also share one test pass (test_pass):
    TEST_DRAWS = 16 draws per input at alpha = 1 for every mc<m> / mc<m>_T, and n_blocks(m) x m draws at its alpha per
    mc<m>_alpha, on capture.CURVE_STREAM. Each m reads n_blocks(m) disjoint consecutive m-draw blocks; per block the
    per-example record and the ED to the reference draws are computed batch by batch (Blocks keeps no draws). The row
    is the mean of the block rows' metric values; m = 1 is a point mass. Results wait in fits / outputs, keyed
    (seed, method name), until each method's own fit / predict call takes them."""

    def __init__(self, methods: list):
        self.methods, self.fits, self.outputs = methods, {}, {}

    def fit_T(self, ad: ModelAdapter, seed: int, dev) -> None:
        todo = sorted((a for a in self.methods if a.calib == "T" and load_fit(ad, seed, a.name) is None),
            key=lambda a: a.m)
        n = todo[-1].m
        net, sampler = network(ad, seed, dev)
        t0 = time.time()
        fit_ids, hold_ids, n_a, t_fit, t_hold, base = fit_rows(ad, seed, dev)
        ba, bh = pool_batches(ad, seed, fit_ids[:n_a]), pool_batches(ad, seed, hold_ids)
        br = pool_batches(ad, seed, fit_ids[n_a:]) if len(fit_ids) > n_a else []
        zf = torch.cat([pool_logits(net, sampler, b, st, n, dev) for b, st in ((ba, FIT_STREAM),
            (br, FIT_REST_STREAM)) if b], 1)
        zh = pool_logits(net, sampler, bh, HOLD_STREAM, n, dev)
        print(f"  T fits {[a.name for a in todo]}: {n} draws of {len(fit_ids)} fit + {len(hold_ids)} holdout pool "
            f"rows cached [{time.time() - t0:.0f}s]", flush=True)
        for a in todo:
            m = a.m
            rec = fit_T(zf[:m], zh[:m], t_fit, t_hold, dev, ad.head) | base | {"m": m, "seconds": time.time() - t0,
                "fit_kl_T1_alpha_rows": mix_kl(t_fit[:n_a], zf[:m, :n_a], head=ad.head).mean().item()}
            self.fits[(seed, a.name)] = rec
            print(f"  {a.name}: T {rec['T']:.4g}  fit KL {rec['fit_kl']:.5g} (T = 1: {rec['fit_kl_T1']:.5g})",
                flush=True)
        del zf, zh
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def test_pass(self, ad: ModelAdapter, seed: int, ctx) -> None:
        """Per test batch at mc_batch, TEST_DRAWS draws at alpha = 1 shared by every mc<m> /
        mc<m>_T (m reads its n_blocks(m) blocks of them), n_blocks(m) x m draws at its fitted alpha per mc<m>_alpha;
        each block's record and ED against the batch's reference draws (ctx.ref, ctx.draws_np). Under --gpus N each
        process draws its batches (rank_loader), seeded by their index in the unsharded loader."""
        methods = [a for a in self.methods if a.name in ctx.todo]
        fits = {a.name: load_fit(ad, seed, a.name) for a in methods}
        dev = ctx.dev
        net, sampler = network(ad, seed, dev)
        labels = torch.as_tensor(ctx.labels)
        methods_t, methods_a = [a for a in methods if a.calib == "T"], [a for a in methods if a.calib == "alpha"]
        n_t = max((n_blocks(a.m) * a.m for a in methods_t), default=0)
        passes = n_t + sum(n_blocks(a.m, "alpha") * a.m for a in methods_a)
        print(f"  test: {len(labels)} inputs x {passes} draws ({[a.name for a in methods]})", flush=True)
        acc = Blocks(ad.head)
        sig = ad.head == "sigmoid"
        if sig:
            with np.load(ad.draws_path(seed)) as dz:
                top_all = torch.as_tensor(dz["top_answers"]).long()
        ds = ad.test_set(seed)
        if len(ds) != len(labels):
            raise RuntimeError(f"the test set holds {len(ds)} rows, the reference {len(labels)}")
        ld, r0 = ad.rank_loader(ds, ad.mc_batch)
        r1 = r0 + len(ld.dataset)
        a, t0 = r0, time.time()
        for i, (x, y, _) in enumerate(ld, start=r0 // ad.mc_batch):
            b = a + len(y)
            yl = torch.as_tensor(heads.sparse_labels(y)[0]) if sig else y
            if not torch.equal(yl.long(), labels[a:b].long()):
                raise RuntimeError(f"test batch {i}: labels differ from the stored test reference (data or order)")
            ref_b = {k: v[a:b] for k, v in ctx.ref.items()}
            tt = torch.as_tensor(ctx.draws_np[a:b]).to(dev).float()
            top = top_all[a:b].to(dev) if sig else None
            if sig:
                tt = heads.bernoulli_embedding(tt)
            w_t = {geom: ED.pair_mean(f(tt), None) for geom, f in ED.GEOMS.items()}
            if n_t:
                zt = draw_logits(net, sampler, x, batch_seed(TEST_STREAM, i), n_t, dev)
                for method in methods_t:
                    for g, (s, e) in enumerate(blocks(method.m)):
                        acc.add(f"mc{method.m}", g, zt[s:e], 1.0, ref_b, tt, w_t, top)
                        acc.add(method.name, g, zt[s:e], fits[method.name]["T"], ref_b, tt, w_t, top)
                del zt
            for method in methods_a:
                sampler.set_alpha(fits[method.name]["alpha"])
                try:
                    za = draw_logits(net, sampler, x, batch_seed(TEST_STREAM, i),
                        n_blocks(method.m, "alpha") * method.m, dev)
                finally:
                    sampler.set_alpha(1.0)
                for g, (s, e) in enumerate(blocks(method.m, "alpha")):
                    acc.add(method.name, g, za[s:e], 1.0, ref_b, tt, w_t, top)
            a = b
            CF._progress(f"test {ad.model} seed {seed}", i - r0 // ad.mc_batch, len(ld), a - r0, r1 - r0, passes, t0)
        if a != r1:
            raise RuntimeError(f"the test loader gave rows [{r0}, {a}), its dataset rows [{r0}, {r1})")
        acc.gather()
        for method in methods:
            out = {}
            for o in method.outputs:
                kind = None if o == f"mc{method.m}" else method.calib
                out[o] = Output(None, None, None, blocks=[acc.block(o, g) for g in range(n_blocks(method.m, kind))],
                    extra=method.row_extra(ad, kind, fits[method.name], dev)
                    | ({"check_curve_m": method.m} if kind is None else {}))
            self.outputs[(seed, method.name)] = out


class MCMethod(Method):
    """The calibrated MC-m family, m forward passes per test input (softmax, choice and sigmoid heads).

    mc<m>_T has the outputs mc<m> (plain MC-m) and mc<m>_T (one logit temperature on every draw); its fit is log T by
    L-BFGS on the mean KL(teacher probs_f64 || mean_k softmax(z_k / T)) over the fit rows. mc<m>_alpha tempers the
    posterior (sigma x alpha); its fit is a bounded Brent search on log alpha under common random numbers over
    ALPHA_FIT_N fit rows (alpha_search).
    """
    heads = fit_heads = ("softmax", "choice", "sigmoid")
    needs = ("teacher", "test_ref", "draws", "report")
    fitted, cost_key = True, None

    def __init__(self, m: int, calib: str):
        if calib not in ("T", "alpha"):
            raise ValueError(f"MC calibration {calib!r}")
        self.m, self.calib = m, calib
        self.name = f"mc{m}_{calib}"
        self.outputs = (f"mc{m}", self.name) if calib == "T" else (self.name,)
        self.settings = {"m": m, "calibration": calib, "test_draws": n_blocks(m, calib) * m}
        self.group = DrawGroup([self])

    def check(self, ad: ModelAdapter) -> None:
        self.check_head(ad, "fit")

    def fit(self, ad, seed, dev) -> dict | None:
        """The fits of this (m, calibration): a T fit from the draw group's shared pool cache (fit_T), an alpha search
        on its own m-draw passes."""
        self.check(ad)
        if load_fit(ad, seed, self.name) is not None:
            print(f"{ad.model} {self.name} seed {seed}: fit file exists, skipping", flush=True)
            return None
        if self.calib == "T":
            if (seed, self.name) not in self.group.fits:
                self.group.fit_T(ad, seed, dev)
            return self.group.fits.pop((seed, self.name))
        net, sampler = network(ad, seed, dev)
        t0 = time.time()
        fit_ids, hold_ids, n_a, t_fit, t_hold, base = fit_rows(ad, seed, dev)
        ba, bh = pool_batches(ad, seed, fit_ids[:n_a]), pool_batches(ad, seed, hold_ids)
        m = self.m
        print(f"  {self.name}: alpha search ({m} passes over {n_a} fit rows per evaluation)", flush=True)
        rec = alpha_search(lambda a: pool_kl(net, sampler, ba, t_fit[:n_a], FIT_STREAM, m, a, dev, ad.head))
        rec |= {"holdout_kl": pool_kl(net, sampler, bh, t_hold, HOLD_STREAM, m, rec["alpha"], dev, ad.head),
            "holdout_kl_alpha1": pool_kl(net, sampler, bh, t_hold, HOLD_STREAM, m, 1.0, dev, ad.head),
            "n_fit": n_a, "n_holdout": len(hold_ids)} | base | {"m": m, "seconds": time.time() - t0}
        ft = load_fit(ad, seed, f"mc{m}_T")
        rec["check_alpha1_vs_T1"] = None if ft is None else abs(rec["fit_kl_alpha1"] - ft["fit_kl_T1_alpha_rows"])
        print(f"  {self.name}: alpha {rec['alpha']:.4g} ({rec['n_evals']} evaluations)  fit KL {rec['fit_kl']:.5g} "
            f"(alpha = 1: {rec['fit_kl_alpha1']:.5g})  |alpha = 1 - T = 1| {rec['check_alpha1_vs_T1']}", flush=True)
        return rec

    def predict(self, ad, seed, fit, ctx) -> dict:
        """This method's outputs from the draw group's one test pass (run at the first of its methods the driver
        predicts)."""
        self.check(ad)
        if (seed, self.name) not in self.group.outputs:
            self.group.test_pass(ad, seed, ctx)
        return self.group.outputs.pop((seed, self.name))

    def row_extra(self, ad, kind, fit, dev) -> dict:
        """The row fields beside the block-averaged metrics."""
        m = self.m
        out = {"m": m, "point": m == 1, "calibration": CALIB_OF[kind], "forward_passes": m, "flops_rel": float(m),
            "test_draws": n_blocks(m, kind) * m, "ed_kind": "mc_draws", "ed_draws": m,
            "ed_ref_draws": ad.ref_draws, "ed_within": within(m),
            "streams": {"test": TEST_STREAM, **({} if kind is None else fit["streams"])},
            "seed_rule": f"stream * {SEED_STRIDE} + batch index at mc_batch {ad.mc_batch}", "noise": config.NOISE,
            "gpu": TOL.device_gpu(dev), **noise_tag()}
        if kind == "T":
            out |= {k: fit[k] for k in ("T", "fit_kl", "holdout_kl", "fit_kl_T1", "holdout_kl_T1")}
        elif kind == "alpha":
            out |= {k: fit[k] for k in ("alpha", "fit_kl", "holdout_kl", "fit_kl_alpha1", "holdout_kl_alpha1",
                "n_evals", "at_bound", "widened", "alpha_fit_n", "alpha_subset_seed", "check_alpha1_vs_T1")}
        if kind is not None:
            out |= {"fit_file": ad.fit_path(fit["seed"], self.name).name, "fit_gpu": fit["gpu"]}
        return out

    def sig(self, fit):
        return None if fit is None else [fit[self.calib]]

    def cost(self, ad, seed, ctx) -> dict:
        """m full forward passes (the MC curve's convention)."""
        return {"flops_rel": float(self.m)}
