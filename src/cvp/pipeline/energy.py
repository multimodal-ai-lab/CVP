"""The test-set energy distance (ED) of a method to the MC reference draws.

    relative_energy, pair_mean   the relative ED of student draws to teacher draws (U-statistics, chunked)
    full_ed                      the mean full-draw ED of a logit Gaussian to all teacher draws (both geometries)
    rel_ed, teacher_within, method_ed, halves_curve   the pipeline's per-image ED of a method and the MC-m halves curve
    sigmoid_ed                   the VQA head's ED on the reference's top-K answers in the Bernoulli embedding

    ed = method_ed({"kind": "gauss", "mu": mu, "var": var}, draws, teacher_within(draws, dev), dev)
"""
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from cvp.evaluation import heads
from cvp.pipeline.config import MAX_BLOCKS
from cvp.sampling import counter_rng as CR, ddp

# ── the relative energy distance ──────────────────────────────────────────────────────────────────────────────────────
EPS          = {"mi": 1e-5, "mi_abs": 1e-5, "pvar": 1e-8, "mkl": 1e-5,     # inside each log: below the teachers' 1st-percentile MI / mkl
    "energy_h": 1e-6, "energy_e": 1e-6, "risk": 1e-6}     # (CIFAR-100 mkl p1 1.6e-5); pvar far below a typical top-class Var;
                                            # energy: added to the teacher within term (only guards a zero spread)

ENERGY_SUBSET_SEED = 4242                   # the fixed teacher subset of holdout checks

ENERGY_FULL_S  = 256                        # student draws of the full-draw ED report (seeded)
PAIR_BUDGET  = 2 ** 25                      # floats per chunk of pairwise differences (images x Sa x Sb x K)


def _pair_mean(a: torch.Tensor, b: torch.Tensor, same: bool) -> torch.Tensor:
    """Per image, the mean Euclidean distance between the rows of a [c, Sa, K] and b [c, Sb, K]; same = the U-statistic
    over i != j of one set (a is b)."""
    d = ((a.unsqueeze(2) - b.unsqueeze(1)).pow(2).sum(-1) + 1e-30).sqrt()        # [c, Sa, Sb]
    if not same:
        return d.mean((1, 2))
    n = a.shape[1]
    return (d.sum((1, 2)) - d.diagonal(dim1=1, dim2=2).sum(-1)) / (n * (n - 1))


def pair_mean(a: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """_pair_mean chunked over images to PAIR_BUDGET floats, each chunk recomputed in the backward pass; b None =
    the within-set U-statistic of a."""
    same = b is None
    b = a if same else b
    c = max(1, PAIR_BUDGET // (a.shape[1] * b.shape[1] * a.shape[2]))
    out = []
    for i in range(0, len(a), c):
        ai, bi = a[i:i + c], b[i:i + c]
        if torch.is_grad_enabled() and (ai.requires_grad or bi.requires_grad):
            out.append(torch.utils.checkpoint.checkpoint(_pair_mean, ai, bi, same, use_reentrant=False))
        else:
            out.append(_pair_mean(ai, bi, same))
    return torch.cat(out)


def relative_energy(q: torch.Tensor, t: torch.Tensor, w_t: torch.Tensor, geom: str, eps: float,
        n_t: int | None = None, gen: torch.Generator | None = None) -> torch.Tensor:
    """Per image (2 E||f(t) - f(q)|| - W_t - E||f(q) - f(q')||) / (W_t + eps) for student draws q [B, Sq, K] and teacher
    draws t [B, St, K], W_t the teacher's within U-statistic (all draws, precomputed); f = sqrt (geom h) or identity
    (geom e). n_t < St: the cross term uses a random subset of n_t teacher draws per image, without replacement (gen:
    a seeded generator for a fixed subset, None for the global RNG)."""
    if n_t is not None and n_t < t.shape[1]:
        idx = torch.rand(t.shape[:2], device=t.device, generator=gen).argsort(-1)[:, :n_t]
        t = t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.shape[2]))
    f = (lambda x: (x.clamp_min(0) + 1e-12).sqrt()) if geom == "h" else (lambda x: x)
    fq, ft = f(q), f(t.float())
    return (2 * pair_mean(fq, ft) - w_t - pair_mean(fq, None)) / (w_t + eps)


# ── devices ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def fork_devices(dev: torch.device) -> list:
    return [dev] if dev.type == "cuda" else []


# ── per-image ED of a method ──────────────────────────────────────────────────────────────────────────────────────────
DIR_DRAWS     = ENERGY_FULL_S      # pend2: Dirichlet draws per image (= full_ed's Gaussian student draws, 256)
DIR_SEED      = 0                     # pend2: torch.manual_seed of its Dirichlet draws
CHUNK         = 64                    # images per ED chunk (full_ed's; the Gaussian draws depend on it)

GEOMS = {"h": lambda x: (x.clamp_min(0) + 1e-12).sqrt(), "e": lambda x: x}


@torch.no_grad()
def full_ed(mu: torch.Tensor, v: torch.Tensor, t: torch.Tensor, dev, topk: torch.Tensor | None = None) -> dict:
    """Mean over images of the full-draw relative ED, both geometries: all teacher draws t [N, St, K] against
    ENERGY_FULL_S seeded student draws of N(mu, v) on dev, W_t recomputed from all teacher draws. topk (sigmoid
    heads): the teacher's top-K answers per image, the student draws embedded as [p, 1 - p] (t already is)."""
    gen = torch.Generator(device=dev).manual_seed(ENERGY_SUBSET_SEED)
    out = {"h": [], "e": []}
    for i in range(0, len(mu), 64):
        m, s = mu[i:i + 64].to(dev), v[i:i + 64].to(dev).clamp_min(0).sqrt()
        if topk is None:
            q = F.softmax(m.unsqueeze(1) + s.unsqueeze(1) * torch.randn(len(m), ENERGY_FULL_S, m.shape[1], device=dev,
                generator=gen), -1)
        else:
            ki = topk[i:i + 64].to(dev)
            m, s = m.gather(-1, ki), s.gather(-1, ki)
            q = torch.sigmoid(m.unsqueeze(1) + s.unsqueeze(1) * torch.randn(len(m), ENERGY_FULL_S, m.shape[1],
                device=dev, generator=gen))
            q = torch.cat([q, 1 - q], -1)
        tt = t[i:i + 64].to(dev).float()
        for geom, f in (("h", lambda x: (x.clamp_min(0) + 1e-12).sqrt()), ("e", lambda x: x)):
            out[geom].append(relative_energy(q, tt, pair_mean(f(tt), None), geom, EPS[f"energy_{geom}"]))
    return {f"ed_full_{g}": torch.cat(x).mean().item() for g, x in out.items()}


def rel_ed(q: torch.Tensor, t: torch.Tensor, w_t: torch.Tensor, geom: str, within: str) -> torch.Tensor:
    """Per image relative ED of draws q [c, Sq, K] to t [c, St, K]; within "u" = relative_energy
    (U-statistic W_q), "v" = the V-statistic W_q (the empirical measure; 0 for a single draw)."""
    eps = EPS[f"energy_{geom}"]
    if within == "u":
        return relative_energy(q, t, w_t, geom, eps)
    f = GEOMS[geom]
    fq, ft = f(q), f(t)
    w_q = torch.zeros_like(w_t) if q.shape[1] == 1 else pair_mean(fq, fq)
    return (2 * pair_mean(fq, ft) - w_t - w_q) / (w_t + eps)


@torch.no_grad()
def teacher_within(draws: torch.Tensor, dev) -> dict:
    """W_t per image and geometry over all reference draws (full_ed's pair_mean(f(t), None)), on dev; under --gpus N
    each process computes its chunks (ddp.chunks)."""
    out = {g: [] for g in GEOMS}
    for i in ddp.chunks(len(draws), CHUNK):
        tt = draws[i:i + CHUNK].to(dev).float()
        for g, f in GEOMS.items():
            out[g].append(pair_mean(f(tt), None))
    return {g: torch.cat(ddp.rows(v)).to(dev) for g, v in out.items()}


@torch.no_grad()
def method_ed(spec: dict, draws: torch.Tensor, w: dict, dev, noise: str = "cuda") -> dict:
    """{geom: per-image ED [N]} of one method (full_ed's chunking and seeded Gaussian draws for gauss). noise "counter"
    (cvp.pipeline's NOISE): the same seeds and call order through cvp.sampling.counter_rng (GPU-independent); a
    chunk's counter offset follows from its first row, so under --gpus N each process takes its chunks
    (ddp.chunks)."""
    gen = torch.Generator(device=dev).manual_seed(ENERGY_SUBSET_SEED)
    cs_gauss = CR.CounterStream(ENERGY_SUBSET_SEED, CR.STREAMS["ed_gauss"])
    cs_dir = CR.CounterStream(DIR_SEED, CR.STREAMS["ed_dirichlet"])
    out = {g: [] for g in GEOMS}
    with torch.random.fork_rng(devices=fork_devices(dev)):
        torch.manual_seed(DIR_SEED)
        for i in ddp.chunks(len(draws), CHUNK):
            if spec["kind"] == "gauss":     # full_ed's student draws, call for call
                m, s = spec["mu"][i:i + CHUNK].to(dev), spec["var"][i:i + CHUNK].to(dev).clamp_min(0).sqrt()
                shape = (len(m), ENERGY_FULL_S, m.shape[1])
                cs_gauss.offset = i * ENERGY_FULL_S * m.shape[1]
                eps = torch.randn(*shape, device=dev, generator=gen) if noise == "cuda" else cs_gauss.normal(shape, dev)
                q = F.softmax(m.unsqueeze(1) + s.unsqueeze(1) * eps, -1)
            elif spec["kind"] == "dirich":
                a = spec["alpha"][i:i + CHUNK].to(dev).double()
                cs_dir.offset = i * DIR_DRAWS * a.shape[1] * CR.GAMMA_TRIES   # gamma's tries x numel per chunk
                if noise == "cuda":
                    q = torch.distributions.Dirichlet(a).sample((DIR_DRAWS,)).transpose(0, 1).float()
                else:
                    q = CR.dirichlet(a.unsqueeze(1).expand(-1, DIR_DRAWS, -1).contiguous(), cs_dir).float()
            elif spec["kind"] in ("draws", "points"):   # [N, S, K]: random draws (U-statistic, V for one draw), or the
                q = spec["probs"][i:i + CHUNK].to(dev).float()   # atoms of a discrete predictive (V-statistic)
            else:
                q = spec["probs"][i:i + CHUNK].to(dev).float().unsqueeze(1)
            tt = draws[i:i + CHUNK].to(dev).float()
            for g in GEOMS:
                within = "v" if q.shape[1] == 1 or spec["kind"] == "points" else "u"
                out[g].append(rel_ed(q, tt, w[g][i:i + CHUNK].to(dev), g, within).cpu())
    return {g: torch.cat(ddp.rows(v)) for g, v in out.items()}


@torch.no_grad()
def halves_curve(draws: torch.Tensor, dev) -> dict:
    """MC-m from the first half of the reference draws against all of the second half (no independent set); under
    --gpus N each process computes its chunks (ddp.chunks)."""
    half = draws.shape[1] // 2
    w2 = teacher_within(draws[:, half:], dev)
    ms = [m for m in (2 ** k for k in range(12)) if m <= half]
    curve = {}
    for m in ms:
        blocks = []
        for b in range(min(MAX_BLOCKS, half // m)):
            acc = {f"ed_{g}_{wq}": [] for g in GEOMS for wq in ("v", "u")}
            for i in ddp.chunks(len(draws), CHUNK):
                q = draws[i:i + CHUNK, b * m:(b + 1) * m].to(dev).float()
                t = draws[i:i + CHUNK, half:].to(dev).float()
                for g in GEOMS:
                    for wq in ("v", "u") if m >= 2 else ("v",):
                        acc[f"ed_{g}_{wq}"].append(rel_ed(q, t, w2[g][i:i + CHUNK], g, wq))
            acc = {k: ddp.rows(v) for k, v in acc.items()}
            blocks.append({k: torch.cat(v).to(dev).mean().item() for k, v in acc.items() if v})
        curve[m] = {k: float(np.mean([r[k] for r in blocks])) for k in blocks[0]} | {"n_blocks": len(blocks)}
        c = curve[m]
        u = "" if m < 2 else f" / {c['ed_h_u']:.4f} (U)"
        print(f"  MC-{m:<3d} ({len(blocks)} blocks) vs the other half: ED_h {c['ed_h_v']:.4f} (V){u}  "
            f"ED_e {c['ed_e_v']:.4f} (V)", flush=True)
    return {"note": f"MC-m = disjoint m-draw blocks of reference draws [0, {half}) against all of [{half}, "
        f"{2 * half}), up to {MAX_BLOCKS} blocks per m; _v: W_q as the V-statistic (the empirical m-draw measure), _u: "
        f"the U-statistic (m >= 2); no independent draw set", "half": half, "curve": curve}


@torch.no_grad()
def sigmoid_ed(spec: dict, draws: torch.Tensor, top: torch.Tensor, dev, noise: str = "cuda") -> dict:
    """The VQA head's ED on the reference's top-K answers in the Bernoulli embedding; under --gpus N
    each process takes its chunks (ddp.chunks, the counter offset from a chunk's first row)."""
    gen = torch.Generator(device=dev).manual_seed(ENERGY_SUBSET_SEED)
    cs = CR.CounterStream(ENERGY_SUBSET_SEED, CR.STREAMS["ed_gauss"])
    out = {g: [] for g in GEOMS}
    for i in ddp.chunks(len(draws), CHUNK):
        ki = top[i:i + CHUNK].to(dev)
        if spec["kind"] == "gauss":
            m = spec["mu"][i:i + CHUNK].to(dev).gather(-1, ki)
            s = spec["var"][i:i + CHUNK].to(dev).clamp_min(0).sqrt().gather(-1, ki)
            shape = (len(m), ENERGY_FULL_S, m.shape[1])
            cs.offset = i * ENERGY_FULL_S * m.shape[1]
            eps = torch.randn(*shape, device=dev, generator=gen) if noise == "cuda" else cs.normal(shape, dev)
            q = torch.sigmoid(m.unsqueeze(1) + s.unsqueeze(1) * eps)
        elif spec["kind"] == "point":
            q = spec["probs"][i:i + CHUNK].to(dev).float().gather(-1, ki).unsqueeze(1)
        else:
            raise ValueError(f"sigmoid head: no ED for a {spec['kind']!r} distribution")
        q = heads.bernoulli_embedding(q)
        tt = heads.bernoulli_embedding(draws[i:i + CHUNK].to(dev)).float()
        for g, f in GEOMS.items():
            w_t = pair_mean(f(tt), None)
            out[g].append(rel_ed(q, tt, w_t, g, "v" if q.shape[1] == 1 else "u").cpu())
    return {g: torch.cat(ddp.rows(v)) for g, v in out.items()}
