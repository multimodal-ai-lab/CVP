"""MC captures of one model through its adapter: the train teacher, the test reference, its MC-m curve and draws.

Each step samples the network's weights through the adapter's sampler in exact fp32. The noise is seeded per batch
(config.batch_seed), so a batch's draws do not depend on the batches before it. config.NOISE picks
torch's CUDA generators or the device-independent counter RNG. The steps are teacher, test, draws, merge (after
--shard K N), port and refdraws; each function says what it writes. A step skips an output that exists. The step
val_teacher (never a default) runs teacher on the held-out validation split (ModelAdapter.on_val), for the fits on val.
The step curve (never a default) draws the test step's MC-m curve against the stored test reference (a ported model's).

    uv run -m cvp.pipeline.capture --models cifar10_resnet20_ivon --seeds 0 --steps teacher
    uv run -m cvp.pipeline.capture --models eyepacs_vitb16_ivon --steps teacher test --shard 0 4   # then --steps merge
    uv run -m cvp.pipeline.capture --models eyepacs_vitb16_ivon --steps teacher test --gpus 4      # torchrun, merged
    uv run -m cvp.pipeline.capture --models cifar100_vitb16_ivon --seeds 0 --steps curve --shard 0 8   # then merge
"""
import json
import math
import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from cvp.evaluation import heads, names
from cvp.evaluation.fidelity import compare, downstream, entropy, per_image_kl
from cvp.evaluation.heads import member_kl
from cvp.pipeline import capture_files as CF, cli, config, tolerance as TOL, views
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.config import (
    CURVE_STREAM,
    MAX_BLOCKS,
    REF_STREAM,
    REPO,
    TEACHER_STREAM,
    batch_seed,
    noise_of,
    noise_tag,
)
from cvp.sampling import FlatSampler, ddp

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

STEPS          = ("teacher", "test", "draws", "port", "refdraws")   # + merge (after --shard runs); an adapter runs
#                                                   the steps of its kind (cnn / vit / vitb / medcnn / rn50:
#                                                   teacher / test / draws / merge, a ported model: its capture_steps)
CURVE_DRAWS    = 256                # independent test draws of the MC-m curve (stream 2)

# ══════════════════════════════════════════════════════════════════════════════

PORTED = ("port", "refdraws")   # the steps of a ported (spec) model
TEACHER_KEYS = {"softmax": ("probs", "logit_mean", "logit_var", "mean_sample_entropy", "probs_f64", "mkl_official",
    "mi_member_kl", "map_correct", "question_id", "labels"), "sigmoid": ("probs", "probs_f64", "logit_mean",
    "logit_var", "mean_sample_entropy", "mi_member_kl", "map_correct", "question_id", "labels", "label_scores")}
BLOCK_RECORD = ("kl", "conf", "entropy", "mi", "correct", "bce", "brier")   # sigmoid: heads.per_example per block

def shard_loader(ad: ModelAdapter, ds, batch: int, shard: tuple[int, int]):
    """(loader, its batch indices) of shard (k, n): the batches i % n == k of the unsharded loader, same contents."""
    k, n = shard
    n_batches = math.ceil(len(ds) / batch)
    if not 0 <= k < n <= n_batches:
        raise ValueError(f"shard {k} of {n}: needs 0 <= k < n <= {n_batches} batches")
    mine = list(range(k, n_batches, n))
    if n == 1:
        return ad.loader(ds, batch), mine
    rows = [j for i in mine for j in range(i * batch, min((i + 1) * batch, len(ds)))]
    return ad.loader(Subset(ds, rows), batch), mine


def _nan_to_none(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def native_dir(root, model: str):
    """root/<model> (root REPO-relative or absolute)."""
    return REPO / root / model


def native(ad: ModelAdapter, root) -> None:
    """--native_out: the adapter's files under native_dir(root, model) (adapter.out_dir) and, for a ported model, the
    native file names (SpecAdapter.native): a verification capture never touches the report dir."""
    ad.out_dir, ad.native = native_dir(root, ad.model), True


def check_head(ad: ModelAdapter, step: str, drawn: tuple = ("softmax", "sigmoid")) -> None:
    """The teacher / test steps draw the softmax and sigmoid heads, the draws step the softmax head (the LLM choice
    heads: their venvs' producers and port); the sigmoid head on a labelled test set only."""
    if ad.head not in drawn:
        raise NotImplementedError(f"{ad.model}: the {step} step draws {' / '.join(drawn)} predictives only (head "
            f"{ad.head!r})")
    if ad.head == "sigmoid" and not views.labelled(ad):
        raise NotImplementedError(f"{ad.model}: the sigmoid head's {step} step needs labels (an unlabelled view)")


def ported_guard(ad: ModelAdapter, step: str) -> None:
    """A ported model (capture_steps "port") never overwrites the port's files: its teacher writes only under the
    native name (SpecAdapter.native: the pipeline's teacher_train_seed<N>_mc<S>.npz, not the ported _ported.npz),
    its test step only into a verification dir (out_dir, capture --native_out: the test reference, curve and draws
    files have the port's names)."""
    if "port" in ad.capture_steps and (step == "teacher" and not ad.native or step == "test" and ad.out_dir is None):
        raise RuntimeError(f"{ad.model}: the {step} step of a ported model runs only under capture --native_out "
            "(native names, a verification dir): it would overwrite the ported files")


def ref_stream(ad: ModelAdapter) -> int:
    """REF_STREAM, or a view's own reference stream (cvp.pipeline.views: an OOD set's)."""
    return REF_STREAM if ad.view is None else ad.view.ref_stream


def curve_plan(ad: ModelAdapter) -> tuple[tuple[int, ...], int]:
    """(m values, draws) of the test step's MC-m curve: the adapter's m_values and CURVE_DRAWS, or a view's own curve
    (views.View.curve: ((), 0) draws none)."""
    if ad.view is None or ad.view.curve is None:
        return tuple(ad.m_values), CURVE_DRAWS
    return ad.view.curve


def seed_draws(sampler: FlatSampler, seed: int) -> None:
    """Seed the draws that follow: NOISE "cuda" torch's global generators, "counter" the sampler's counter key."""
    if config.NOISE == "cuda":
        torch.manual_seed(seed)
    else:
        sampler.seed(seed)


@torch.no_grad()
def sigmoid_teacher_batch(net, sampler, x, y: torch.Tensor, S: int, seed: int) -> dict[str, np.ndarray]:
    """One pool batch of the sigmoid head's teacher (see teacher): float64 sums over the S draws of the raw
    answer logits z, their squares, p = sigmoid(z) and the Bernoulli entropy (heads.entropy, summed over answers); y
    the dense soft labels [B, A] (stored sparse), map_correct the MAP top answer's soft VQA score."""
    z0 = net(x)
    seed_draws(sampler, seed)
    az = az2 = ap = ah = 0.0
    for _ in range(S):
        with sampler.draw():
            z = net(x).double()
        p = heads.probs("sigmoid", z)
        az, az2, ap, ah = az + z, az2 + z * z, ap + p, ah + heads.entropy("sigmoid", p)
    zm, pbar, hbar = az / S, ap / S, ah / S
    idx, score = heads.sparse_labels(y)
    return {"probs": pbar.float().cpu().numpy(), "probs_f64": pbar.cpu().numpy(),
        "logit_mean": zm.float().cpu().numpy(), "logit_var": (az2 / S - zm * zm).clamp_min(0).float().cpu().numpy(),
        "mean_sample_entropy": hbar.float().cpu().numpy(),
        "mi_member_kl": (heads.entropy("sigmoid", pbar) - hbar).cpu().numpy(),
        "map_correct": y.gather(1, z0.argmax(-1, keepdim=True).cpu()).squeeze(1).numpy(), "labels": idx,
        "label_scores": score}


def curve_blocks(ms: tuple, n_curve: int) -> set[tuple[int, int]]:
    """The (m, g) blocks of the MC-m curve: up to MAX_BLOCKS disjoint consecutive m-draw blocks of n_curve draws."""
    return {(m, g) for m in ms for g in range(min(MAX_BLOCKS, n_curve // m))}


def block_outputs(ad: ModelAdapter, blocks: set) -> dict[str, list]:
    """The per-batch output lists of the curve blocks: the block mean bp_m<m>g<g> and mean draw entropy bh_m<m>g<g>,
    or under the sigmoid head the block record BLOCK_RECORD."""
    fields = BLOCK_RECORD if ad.head == "sigmoid" else ("bp", "bh")
    return {f"{a}_m{m}g{g}": [] for m, g in blocks for a in fields}


@torch.no_grad()
def curve_batch(ad: ModelAdapter, net, sampler, x, i: int, ms: tuple, n_curve: int, blocks: set, ref: dict | None,
        out: dict) -> None:
    """The MC-m curve's draws of test batch i (its index in the unsharded loader): n_curve draws on CURVE_STREAM,
    each block's mean appended to out (block_outputs); the sigmoid head scores each block against the batch's
    reference ref (heads.reference) at once."""
    seed_draws(sampler, batch_seed(CURVE_STREAM, i))
    acc = {}
    for d in range(n_curve):
        with sampler.draw():
            p = heads.probs(ad.head, net(x))
        e = heads.entropy(ad.head, p)
        for m in ms:
            b = (m, d // m)
            if b not in blocks:
                continue
            s = acc.get(b, (0.0, 0.0))
            acc[b] = (s[0] + p, s[1] + e)
            if (d + 1) % m == 0:
                q, h = acc[b][0] / m, acc[b][1] / m
                if ref is not None:
                    rec = heads.per_example(ad.head, q, heads.entropy(ad.head, q) - h, ref)
                    for a in BLOCK_RECORD:
                        out[f"{a}_m{m}g{b[1]}"].append(torch.from_numpy(rec[a]))
                else:
                    out[f"bp_m{m}g{b[1]}"].append(q.cpu())
                    out[f"bh_m{m}g{b[1]}"].append(h.cpu())
                del acc[b]


@torch.no_grad()
def teacher(ad: ModelAdapter, seed: int, dev: torch.device, shard: tuple[int, int] = (0, 1)) -> None:
    """Capture the train teacher: S = ad.teacher_draws draws over every pool row on noise stream 0, labels unused.

    The softmax file holds `probs`, the log-softmax logit moments (`logit_mean` / `logit_var`, the L-EDD target),
    `mean_sample_entropy`, the float64 Proxy-EnD2 target (`probs_f64` and `mkl_official`, the mean member
    KL(pbar || p_m) of Ryabinin, Malinin & Gales 2021, Eq. 17) and `mi_member_kl` (the MI). The sigmoid head stores
    the raw-logit moments, the Bernoulli entropy and MI summed over answers, and sparse labels (sigmoid_teacher_batch).
    """
    check_head(ad, "teacher")
    ported_guard(ad, "teacher")
    dest = ad.own_teacher_path(seed)
    S = ad.teacher_draws   # the adapter's MC count (adapters/base.py "MC")
    if CF.teacher_done(ad, dest):
        print(f"teacher: {dest} exists, skipping", flush=True)
        return
    part = CF._shard_path(dest, shard)
    if shard[1] > 1 and part.exists():
        print(f"teacher: {part} exists, skipping", flush=True)
        return
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    ds = ad.pool(seed)
    ld, mine = shard_loader(ad, ds, ad.mc_batch, shard)
    out = {k: [] for k in TEACHER_KEYS[ad.head]}
    done, t0 = 0, time.time()
    for j, (i, (x, y, q)) in enumerate(zip(mine, ld, strict=True)):
        x = x.to(dev, non_blocking=True)
        if ad.head == "sigmoid":
            for k, v in sigmoid_teacher_batch(net, sampler, x, y, S, batch_seed(TEACHER_STREAM, i)).items():
                out[k].append(v)
        else:
            out["map_correct"].append((net(x).argmax(-1).cpu() == y).numpy())
            seed_draws(sampler, batch_seed(TEACHER_STREAM, i))
            az = az2 = ap = ah = 0.0
            for _ in range(S):
                with sampler.draw():
                    zt = torch.log_softmax(net(x).double(), -1)
                p = zt.exp()
                az, az2, ap, ah = az + zt, az2 + zt * zt, ap + p, ah - (p * zt).sum(-1)
            zm = az / S
            out["probs"].append((ap / S).float().cpu().numpy())
            out["logit_mean"].append(zm.float().cpu().numpy())
            out["logit_var"].append((az2 / S - zm * zm).clamp_min(0).float().cpu().numpy())
            out["mean_sample_entropy"].append((ah / S).float().cpu().numpy())
            pbar = ap / S                  # the official Proxy-EnD2 target, float64: pbar and E_m KL(pbar || p_m)
            out["probs_f64"].append(pbar.cpu().numpy())
            out["mkl_official"].append(member_kl(pbar, zm).cpu().numpy())
            out["mi_member_kl"].append((-(pbar * pbar.clamp_min(1e-300).log()).sum(-1) - ah / S).cpu().numpy())
            out["labels"].append(y.numpy())
        out["question_id"].append(q.numpy())
        done += len(q)
        CF._progress(f"teacher {ad.model} seed {seed}", j, len(mine), done, len(ld.dataset), S, t0)
    if shard[1] > 1:
        CF._save_shard(part, out, mine, math.ceil(len(ds) / ad.mc_batch), **noise_tag())
        return
    CF.write_teacher(ad, seed, dest, out, t0)


@torch.no_grad()
def test(ad: ModelAdapter, seed: int, dev: torch.device, shard: tuple[int, int] = (0, 1)) -> None:
    """Capture the test set: the MAP predictive, the MC reference with its draws, and an independent MC-m curve.

    The reference takes S = ad.ref_draws draws on noise stream 1 (a view: its own ref_stream) and stores them as
    float16 probs in the same pass. The curve takes CURVE_DRAWS independent draws on stream 2 and splits them into
    disjoint consecutive m-draw blocks, up to MAX_BLOCKS per m; a view can set its own curve (curve_plan). An
    unlabelled view writes no label metric. An existing capture is never redrawn: the score step fills new curve
    metrics on CPU from the stored per-example block scalars.
    """
    check_head(ad, "test")
    ported_guard(ad, "test")
    dest, curve_dest = ad.testref_path(seed), ad.curve_path(seed)
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    if dest.exists() and curve_dest.exists():
        print(f"test: {dest} exists, skipping", flush=True)
        return
    part = CF._shard_path(dest, shard)
    if shard[1] > 1 and part.exists():
        print(f"test: {part} exists, skipping", flush=True)
        return
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    ds = ad.test_images(seed)
    ld, mine = shard_loader(ad, ds, ad.mc_batch, shard)
    ms, n_curve = curve_plan(ad)
    blocks = curve_blocks(ms, n_curve)
    sig, half = ad.head == "sigmoid", S // 2
    out = {k: [] for k in ("map", "ref", "ref_h", "y", "draws") + (("y_scores", "top_answers", "half_mi") if sig
        else ())} | block_outputs(ad, blocks)
    done, t0 = 0, time.time()
    for j, (i, (x, y)) in enumerate(zip(mine, ld, strict=True)):
        x = x.to(dev, non_blocking=True)
        out["map"].append(heads.probs(ad.head, net(x)).cpu())
        seed_draws(sampler, batch_seed(ref_stream(ad), i))
        ap = ah = 0.0
        hp, hh = [0.0, 0.0], [0.0, 0.0]   # sigmoid: the two MC-S/2 halves' sums (refdraws' half_mi)
        dr = None
        for s in range(S):
            with sampler.draw():
                p = heads.probs(ad.head, net(x))
            e = heads.entropy(ad.head, p)
            ap, ah = ap + p, ah + e
            if sig:
                hp[s // half], hh[s // half] = hp[s // half] + p, hh[s // half] + e
            if dr is None:
                dr = torch.empty(len(x), S, p.shape[-1], dtype=torch.float16, device=dev)
            dr[:, s] = p.half()
        out["ref"].append((ap / S).cpu())
        out["ref_h"].append((ah / S).cpu())
        if sig:   # each question's TOP_K answers by the reference mean; dense labels -> sparse; the batch's reference
            top = heads.top_answers(ap / S)
            dr = dr.gather(2, top[:, None].expand(-1, S, -1))
            out["top_answers"].append(top.int().cpu())
            out["half_mi"].append(torch.stack([heads.entropy(ad.head, hp[k] / half) - hh[k] / half for k in (0, 1)],
                1).cpu())
            idx, score = heads.sparse_labels(y)
            out["y"].append(torch.from_numpy(idx))
            out["y_scores"].append(torch.from_numpy(score))
            ref = heads.reference(ad.head, ap / S, ah / S, y.to(dev).float())
        else:
            out["y"].append(y)
        out["draws"].append(dr.cpu())
        curve_batch(ad, net, sampler, x, i, ms, n_curve, blocks, ref if sig else None, out)
        done += len(y)
        CF._progress(f"test {ad.model} seed {seed}", j, len(mine), done, len(ld.dataset), S + n_curve + 1, t0)
    if shard[1] > 1:
        CF._save_shard(part, out, mine, math.ceil(len(ds) / ad.mc_batch), **noise_tag())
        return
    write_test(ad, seed, out, dev, t0)


def write_test(ad: ModelAdapter, seed: int, out: dict[str, list[torch.Tensor]], dev: torch.device, t0: float) -> None:
    """The test reference and its MC-m curve at the adapter's m_values, plus the reference draws file. An
    unlabelled view (views.labelled): its placeholder labels are stored but never read, so no label metric (the curve's
    nll / acc None, mc_reference {}) and of the per-example block scalars only kl_m<m>g<g>. The sigmoid head:
    write_test_sigmoid."""
    if ad.head == "sigmoid":
        write_test_sigmoid(ad, seed, out, dev, t0)
        return
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    dest, curve_dest = ad.testref_path(seed), ad.curve_path(seed)
    labelled = views.labelled(ad)
    y = torch.cat(out["y"]).to(dev)
    pm = torch.cat(out["ref"]).to(dev)
    ref_h = torch.cat(out["ref_h"])
    ref = {"mean": pm, "H": entropy(pm), "MI": entropy(pm) - ref_h.to(dev), "y": y if labelled else None}
    n_curve = curve_plan(ad)[1]
    per_example, curve = curve_rows(ad, out, ref, dev)
    p_map = torch.cat(out["map"]).to(dev)
    mc_reference = {} if not labelled else _nan_to_none({"nll": -pm.gather(-1, y[:, None]).clamp_min(1e-12).log()
        .mean().item(), "acc": (pm.argmax(-1) == y).float().mean().item(), **downstream(pm, y)})
    report = {"schema": names.SCHEMA, "model": ad.model, "seed": seed, "ref_draws": S, "curve_draws": n_curve,
        "n_test": len(y), "max_blocks": MAX_BLOCKS, "curve": curve, "map": _nan_to_none(compare(p_map, None, ref)),
        "mc_reference": mc_reference, "NVIDIA_TF32_OVERRIDE": config.tf32(), **noise_tag(),
        "provenance": test_provenance(ad, seed)}
    prov = json.dumps(report["provenance"])
    ids, labels = np.arange(len(y), dtype=np.int64), y.cpu().numpy().astype(np.int64)
    cli.save_npz(ad.draws_path(seed), question_id=ids, labels=labels, draws=torch.cat(out["draws"]).numpy(),
        mean_probs=pm.cpu().numpy(), mean_sample_entropy=ref_h.numpy(), s_samples=S, stream=ref_stream(ad),
        batch=ad.mc_batch, NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag(), provenance=prov)
    cli.save_npz(dest, question_id=ids, labels=labels, mean_probs=pm.cpu().numpy(),
        mean_sample_entropy=ref_h.numpy(), map_probs=p_map.cpu().numpy(), s_samples=S, curve_draws=n_curve,
        **{k: v.float().cpu().numpy() for k, v in per_example.items()}, **noise_tag(), provenance=prov)
    CF.write_json(curve_dest, report)
    shown = f"MAP NLL {report['map']['nll']:.4f} acc {100 * report['map']['acc']:.2f} | MC-{S} NLL " \
        f"{mc_reference['nll']:.4f} acc {100 * mc_reference['acc']:.2f}" if labelled else f"{len(y)} unlabelled rows, MC-{S}"
    print(f"test: {shown}  [{(time.time() - t0) / 60:.1f} min] -> {dest}, {curve_dest.name}, "
        f"{ad.draws_path(seed).name}", flush=True)


def write_test_sigmoid(ad: ModelAdapter, seed: int, out: dict[str, list[torch.Tensor]], dev: torch.device,
        t0: float) -> None:
    """write_test for the sigmoid head (VQAv2), in the port's VQA format: the reference over every answer with sparse
    labels (labels / label_scores) and the test set's ids (ad.test_ids); the draws file of refdraws (the TOP_K answers'
    draws [N, S, TOP_K] float16, top_answers, half_mi [2, N], here from the reference's own pass); the curve rows by
    heads.from_record from the per-example block records; the softmax head's block scalars (score: the top answer's
    soft VQA score, loss: the summed BCE)."""
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    dest, curve_dest = ad.testref_path(seed), ad.curve_path(seed)
    idx, score = (torch.cat(out[k]).numpy() for k in ("y", "y_scores"))
    y = heads.dense_labels(idx, score, ad.n_classes).to(dev)
    pm, ref_h = torch.cat(out["ref"]).to(dev), torch.cat(out["ref_h"])
    ref = heads.reference(ad.head, pm, ref_h.to(dev), y)
    ref_rec = heads.per_example(ad.head, pm, ref["MI"], ref)
    loss, acc = heads.label_metrics(ad.head)[:2]
    n_curve = curve_plan(ad)[1]
    per_example, curve = curve_rows_sigmoid(ad, out, ref_rec)
    p_map = torch.cat(out["map"]).to(dev)
    mc_reference = _nan_to_none(heads.reference_row(ad.head, pm, y))
    report = {"schema": names.SCHEMA, "model": ad.model, "seed": seed, "ref_draws": S, "curve_draws": n_curve,
        "n_test": len(y), "max_blocks": MAX_BLOCKS, "curve": curve,
        "map": _nan_to_none(heads.compare(ad.head, p_map, None, ref)),
        "mc_reference": mc_reference, "NVIDIA_TF32_OVERRIDE": config.tf32(), **noise_tag(),
        "provenance": test_provenance(ad, seed)}
    prov = json.dumps(report["provenance"])
    ids = ad.test_ids(seed)
    if len(ids) != len(y):
        raise RuntimeError(f"{len(y)} captured rows, the test set has {len(ids)} ids")
    cli.save_npz(ad.draws_path(seed), question_id=ids, draws=torch.cat(out["draws"]).numpy(),
        half_mi=torch.cat(out["half_mi"]).T.contiguous().numpy(), top_answers=torch.cat(out["top_answers"]).numpy(),
        s_samples=S, stream=ref_stream(ad), batch=ad.mc_batch, independent_of_reference=False,
        NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag(), provenance=prov)
    cli.save_npz(dest, question_id=ids, labels=idx, label_scores=score, mean_probs=pm.cpu().numpy(),
        mean_sample_entropy=ref_h.numpy(), map_probs=p_map.cpu().numpy(), s_samples=S, curve_draws=n_curve,
        **per_example, **noise_tag(), provenance=prov)
    CF.write_json(curve_dest, report)
    print(f"test: MAP {loss} {report['map'][loss]:.4f} {acc} {100 * report['map'][acc]:.2f} | MC-{S} {loss} "
        f"{mc_reference[loss]:.4f} {acc} {100 * mc_reference[acc]:.2f}  [{(time.time() - t0) / 60:.1f} min] -> {dest}, "
        f"{curve_dest.name}, {ad.draws_path(seed).name}", flush=True)


@torch.no_grad()
def curve(ad: ModelAdapter, seed: int, dev: torch.device, shard: tuple[int, int] = (0, 1)) -> None:
    """An independent MC-m curve against the STORED test reference, which this step never redraws (the test step
    would: a ported model's reference stays as it is). It draws the test step's curve: CURVE_DRAWS draws per test
    batch on CURVE_STREAM in the same disjoint blocks (curve_batch). It writes ad.indep_curve_path (the test step's
    curve json format) and the block scalars in its .npz, never a file of the port. shard (K, N): the batches
    i % N == K into <npz>_shard<K>of<N>.npz, then --steps merge."""
    check_head(ad, "curve", ("softmax", "sigmoid", "choice"))
    dest = ad.indep_curve_path(seed)
    if dest.exists():
        print(f"curve: {dest} exists, skipping", flush=True)
        return
    part = CF._shard_path(dest.with_suffix(".npz"), shard)
    if shard[1] > 1 and part.exists():
        print(f"curve: {part} exists, skipping", flush=True)
        return
    z = stored_reference(ad, seed)
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    ds = ad.test_set(seed)
    if len(ds) != len(z["mean_probs"]):
        raise RuntimeError(f"curve: the test set holds {len(ds)} rows, {ad.testref_path(seed).name} {len(z['mean_probs'])}")
    ld, mine = shard_loader(ad, ds, ad.mc_batch, shard)
    ms, n_curve = curve_plan(ad)
    blocks = curve_blocks(ms, n_curve)
    sig = ad.head == "sigmoid"
    out = {"row": []} | block_outputs(ad, blocks)
    done, t0 = 0, time.time()
    for j, (i, (x, y, r)) in enumerate(zip(mine, ld, strict=True)):
        rows = slice(i * ad.mc_batch, i * ad.mc_batch + len(r))
        if not torch.equal(torch.as_tensor(r), torch.arange(rows.start, rows.stop)):
            raise RuntimeError(f"curve: test batch {i} holds rows {r[:3].tolist()} ..., not from {rows.start}")
        stored = (z["labels"][rows], z["label_scores"][rows]) if sig else (z["labels"][rows],)
        got = heads.sparse_labels(y) if sig else (np.asarray(y),)
        if not all(np.array_equal(a, b) for a, b in zip(got, stored, strict=True)):
            raise RuntimeError(f"curve: test batch {i}: labels differ from {ad.testref_path(seed).name} (data or order)")
        x = x.to(dev, non_blocking=True)
        ref = heads.reference(ad.head, torch.as_tensor(z["mean_probs"][rows]).to(dev),
            torch.as_tensor(z["mean_sample_entropy"][rows]).to(dev), y.to(dev).float()) if sig else None
        curve_batch(ad, net, sampler, x, i, ms, n_curve, blocks, ref, out)
        out["row"].append(torch.as_tensor(r))
        done += len(r)
        CF._progress(f"curve {ad.model} seed {seed}", j, len(mine), done, len(ld.dataset), n_curve, t0)
    if shard[1] > 1:
        CF._save_shard(part, out, mine, math.ceil(len(ds) / ad.mc_batch), **noise_tag())
        return
    write_curve(ad, seed, out, dev, t0)


def stored_reference(ad: ModelAdapter, seed: int) -> dict[str, np.ndarray]:
    """The arrays of the stored test reference that the curve step reads; raises unless the file records
    s_samples == ad.ref_draws (a stale reference of another MC count under the same file name)."""
    with np.load(ad.testref_path(seed)) as z:
        out = {k: z[k] for k in ("question_id", "labels", "label_scores", "mean_probs", "mean_sample_entropy",
            "s_samples") if k in z.files}
    if "s_samples" not in out or int(out["s_samples"]) != ad.ref_draws:
        raise RuntimeError(f"curve: {ad.testref_path(seed)} holds s_samples {out.get('s_samples')}, the adapter's "
            f"reference has {ad.ref_draws} draws")
    return out


def write_curve(ad: ModelAdapter, seed: int, out: dict[str, list[torch.Tensor]], dev: torch.device, t0: float) -> None:
    """The curve step's json (the test step's curve json: schema, draws, max_blocks, curve; independent_of_reference)
    and npz (question_id and the per-example block scalars of curve_rows, with each block's MI mi_m<m>g<g>)."""
    z = stored_reference(ad, seed)
    dest, n = ad.indep_curve_path(seed), len(z["mean_probs"])
    if not np.array_equal(torch.cat(out["row"]).numpy(), np.arange(n)):
        raise RuntimeError(f"curve: the blocks hold rows other than 0 ... {n - 1} in order")
    pm, ref_h = torch.as_tensor(z["mean_probs"]).to(dev), torch.as_tensor(z["mean_sample_entropy"]).to(dev)
    if ad.head == "sigmoid":
        y = heads.dense_labels(z["labels"], z["label_scores"], ad.n_classes).to(dev)
        ref = heads.reference(ad.head, pm, ref_h, y)
        per_example, rows = curve_rows_sigmoid(ad, out, heads.per_example(ad.head, pm, ref["MI"], ref), mi=True)
    else:
        y = torch.as_tensor(z["labels"]).to(dev) if views.labelled(ad) else None
        per_example, rows = curve_rows(ad, out, {"mean": pm, "H": entropy(pm), "MI": entropy(pm) - ref_h, "y": y}, dev,
            mi=True)
    ms, n_curve = curve_plan(ad)
    prov = CF.provenance(ad, seed, "curve", {"curve": CURVE_STREAM}, {"curve": n_curve, "curve_m": list(ms),
        "max_blocks": MAX_BLOCKS}, test_ref=ad.testref_path(seed))
    report = {"schema": names.SCHEMA, "model": ad.model, "seed": seed, "ref_draws": int(z["s_samples"]),
        "curve_draws": n_curve, "n_test": n, "max_blocks": MAX_BLOCKS, "curve": rows, "independent_of_reference": True,
        "test_ref": ad.testref_path(seed).name, "NVIDIA_TF32_OVERRIDE": config.tf32(),
        **noise_tag(), "provenance": prov}
    cli.save_npz(dest.with_suffix(".npz"), question_id=z["question_id"], curve_draws=n_curve,
        **{k: np.asarray(v.float().cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float32)
        for k, v in per_example.items()}, **noise_tag(), provenance=json.dumps(prov))
    CF.write_json(dest, report)
    print(f"curve: {n} test rows, MC-m for m = {list(ms)} from {n_curve} draws  [{(time.time() - t0) / 60:.1f} min] "
        f"-> {dest}", flush=True)


def curve_rows(ad: ModelAdapter, out: dict, ref: dict, dev: torch.device, mi: bool = False) -> tuple[dict, dict]:
    """(per-example block scalars, the MC-m curve {m: curve_entry}) of the softmax head's curve blocks in out
    (block_outputs, curve_batch) against ref (fidelity.reference; y None on an unlabelled view: only kl_m<m>g<g>);
    mi: also each block's MI per example (mi_m<m>g<g>)."""
    pm, y = ref["mean"], ref["y"]
    per_example, curve = {}, {}
    ms, n_curve = curve_plan(ad)
    for m in ms:
        rows = []
        for g in range(min(MAX_BLOCKS, n_curve // m)):
            q = torch.cat(out[f"bp_m{m}g{g}"]).to(dev)
            q_mi = entropy(q) - torch.cat(out[f"bh_m{m}g{g}"]).to(dev)
            rows.append(_nan_to_none(compare(q, q_mi, ref)))
            per_example[f"kl_m{m}g{g}"] = per_image_kl(q, pm)
            if mi:
                per_example[f"mi_m{m}g{g}"] = q_mi
            if y is not None:
                conf, pred = q.max(-1)
                py = q.gather(-1, y[:, None]).squeeze(-1)
                per_example |= {f"conf_m{m}g{g}": conf, f"score_m{m}g{g}": (pred == y).float(),
                    f"loss_m{m}g{g}": -py.clamp_min(1e-12).log(), f"brier_m{m}g{g}": (q ** 2).sum(-1) - 2 * py + 1}
        curve[m] = curve_entry(rows)
        shown = "" if y is None else \
            f"  NLL {curve[m]['nll']:.4f}  acc {100 * curve[m]['acc']:.2f}  ECE {curve[m]['ece']:.4f}"
        print(f"  MC-{m:<3d} ({len(rows)} blocks)  KL {curve[m]['kl_to_mc']:.4f}{shown}", flush=True)
    return per_example, curve


def curve_rows_sigmoid(ad: ModelAdapter, out: dict, ref_rec: dict, mi: bool = False) -> tuple[dict, dict]:
    """curve_rows for the sigmoid head: the rows by heads.from_record from the blocks' records against the reference's
    record ref_rec; the softmax head's block scalars (score: the top answer's soft VQA score, loss: the summed BCE)."""
    loss, acc = heads.label_metrics(ad.head)[:2]
    fields = (("kl", "kl"), ("conf", "conf"), ("score", "correct"), ("loss", "bce"), ("brier", "brier")) + \
        ((("mi", "mi"),) if mi else ())
    per_example, curve = {}, {}
    ms, n_curve = curve_plan(ad)
    for m in ms:
        rows = []
        for g in range(min(MAX_BLOCKS, n_curve // m)):
            rec = {a: torch.cat(out[f"{a}_m{m}g{g}"]).numpy() for a in BLOCK_RECORD}
            rows.append(_nan_to_none(heads.from_record(ad.head, rec, ref_rec)))
            per_example |= {f"{k}_m{m}g{g}": rec[a] for k, a in fields}
        curve[m] = curve_entry(rows)
        print(f"  MC-{m:<3d} ({len(rows)} blocks)  KL {curve[m]['kl_to_mc']:.4f}  {loss} {curve[m][loss]:.4f}  {acc} "
            f"{100 * curve[m][acc]:.2f}  ECE {curve[m]['ece']:.4f}", flush=True)
    return per_example, curve


def test_provenance(ad: ModelAdapter, seed: int) -> dict:
    """The test step's record (its reference, draws and curve files share it)."""
    ms, n_curve = curve_plan(ad)
    return CF.provenance(ad, seed, "test", {"reference": ref_stream(ad), "curve": CURVE_STREAM},
        {"reference": ad.ref_draws, "curve": n_curve, "curve_m": list(ms), "max_blocks": MAX_BLOCKS})


def curve_entry(rows: list[dict]) -> dict:
    """One m of the MC-m curve: the mean of its blocks' rows (None where a block's value is None) and the rows."""
    return {k: (None if any(r[k] is None for r in rows) else float(np.mean([r[k] for r in rows]))) for k in rows[0]} \
        | {"n_blocks": len(rows), "blocks": rows}


@torch.no_grad()
def draws(ad: ModelAdapter, seed: int, dev: torch.device) -> None:
    """The reference draws of an existing test capture, drawn again on stream 1 and checked against the stored
    reference with tolerance.probs_tol: 1e-5 on the capture's GPU type, 1e-3 on another type under counter noise.
    CUDA noise on another GPU type draws another sample, and the check raises. The MAP needs no RNG."""
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    dest = ad.draws_path(seed)
    if dest.exists():
        print(f"draws: {dest} exists, skipping", flush=True)
        return
    check_head(ad, "draws", ("softmax",))   # the sigmoid head's test step writes its draws
    if not ad.testref_path(seed).exists():
        raise FileNotFoundError(f"draws: no test reference {ad.testref_path(seed)} (run --steps test)")
    with np.load(ad.testref_path(seed)) as z:
        stored = noise_of(z)
    if stored != config.NOISE:
        raise RuntimeError(f"draws: {ad.testref_path(seed).name} was captured with noise {stored!r}, NOISE is "
            f"{config.NOISE!r}: set config.NOISE to {stored!r} to draw it again")
    t0 = time.time()
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    ld = ad.loader(ad.test_images(seed), ad.mc_batch)
    maps, means, ents, drs, ys, done = [], [], [], [], [], 0
    for i, (x, y) in enumerate(ld):
        x = x.to(dev, non_blocking=True)
        maps.append(F.softmax(net(x), -1).cpu())
        seed_draws(sampler, batch_seed(ref_stream(ad), i))
        ap = ah = 0.0
        dr = None
        for s in range(S):
            with sampler.draw():
                p = F.softmax(net(x), -1)
            ap, ah = ap + p, ah + entropy(p)
            if dr is None:
                dr = torch.empty(len(x), S, p.shape[-1], dtype=torch.float16, device=dev)
            dr[:, s] = p.half()
        means.append((ap / S).cpu())
        ents.append((ah / S).cpu())
        drs.append(dr.cpu().numpy())
        ys.append(y.numpy())
        done += len(y)
        CF._progress(f"ref draws {ad.model} seed {seed}", i, len(ld), done, len(ld.dataset), S + 1, t0)
    pm, ph, p_map = torch.cat(means).numpy(), torch.cat(ents).numpy(), torch.cat(maps).numpy()
    with np.load(ad.testref_path(seed)) as z:
        if not np.array_equal(z["labels"], np.concatenate(ys)):
            raise RuntimeError("labels differ from the stored test reference: wrong data or order")
        chk = {"check_map_absdiff_max": float(np.abs(p_map - z["map_probs"]).max()),
            "check_mean_absdiff_max": float(np.abs(pm - z["mean_probs"]).max()),
            "check_entropy_absdiff_max": float(np.abs(ph - z["mean_sample_entropy"]).max())}
    print("draws: recomputed vs stored test reference: " + ", ".join(f"{k} {v:.3g}" for k, v in chk.items()),
        flush=True)
    stored_gpu, gpu = TOL.file_gpu(ad.testref_path(seed)), TOL.device_gpu(dev)
    same = config.NOISE == "counter" or TOL.gpu_type(stored_gpu) == TOL.gpu_type(gpu)   # cuda: one GPU type
    tol = TOL.probs_tol(ad.model, TOL.regime(stored_gpu, gpu, same), "mean")
    bad = {k: v for k, v in chk.items() if not v <= tol}
    if bad:
        raise RuntimeError(f"recomputed reference differs from {ad.testref_path(seed).name}: {bad} > {tol} "
            "(wrong seed / batch / precision / GPU type)")
    cli.save_npz(dest, question_id=np.arange(len(pm), dtype=np.int64), labels=np.concatenate(ys).astype(np.int64),
        draws=np.concatenate(drs), mean_probs=pm, mean_sample_entropy=ph, **chk, s_samples=S, stream=ref_stream(ad),
        batch=ad.mc_batch, NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag(),
        provenance=json.dumps(CF.provenance(ad, seed, "draws", {"reference": ref_stream(ad)}, {"reference": S},
        test_ref=ad.testref_path(seed))))
    print(f"draws: {len(pm)} test images, MC-{S} [{(time.time() - t0) / 60:.1f} min] -> {dest}", flush=True)


def shard_rows(n_rows: int, batch: int, shard: tuple[int, int]) -> tuple[int, int, int, int]:
    """(first batch, end batch, first row, end row) of the K-th of N contiguous batch ranges (the
    split: batches [K nb / N, (K + 1) nb / N) of the nb = ceil(n_rows / batch) batches of the unsharded loader)."""
    k, n = shard
    nb = math.ceil(n_rows / batch)
    if not 0 <= k < n <= nb:
        raise ValueError(f"shard {k} of {n}: needs 0 <= k < n <= {nb} batches")
    b0, b1 = k * nb // n, (k + 1) * nb // n
    return b0, b1, b0 * batch, min(b1 * batch, n_rows)


@torch.no_grad()
def refdraws(ad: ModelAdapter, seed: int, dev: torch.device, shard: tuple[int, int] = (0, 1)) -> None:
    """The stored draws of a ported test reference that has none, in the reference's row order.

    This is an independent MC-S capture on stream 1, so the check against the ported reference does not apply. The
    sigmoid head keeps each question's heads.TOP_K answers by the reference mean (`top_answers`) and the Bernoulli MI
    of the two MC-S/2 halves (`half_mi`). shard (K, N): the K-th contiguous batch range into
    <draws>_shard<K>of<N>.npz; the last shard to finish merges them (capture_files.merge_refdraws)."""
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    dest = ad.draws_path(seed)
    if dest.exists():
        print(f"refdraws: {dest} exists, skipping", flush=True)
        return
    part = CF._shard_path(dest, shard)
    with np.load(ad.testref_path(seed)) as z:
        ids = z["question_id"]
        top = heads.top_answers(torch.as_tensor(z["mean_probs"])) if ad.head == "sigmoid" else None
    if not np.array_equal(ids, ad.test_ids(seed)):
        raise RuntimeError(f"refdraws: {ad.testref_path(seed).name}'s ids are not the test set's")
    b0, b1, r0, r1 = shard_rows(len(ids), ad.mc_batch, shard)
    if shard[1] > 1 and part.exists():
        print(f"refdraws: {part.name} exists, skipping the capture", flush=True)
    else:
        t0 = time.time()
        net, post = ad.load(seed, dev)
        sampler = ad.sampler(post, dev)
        ds = ad.test_images(seed)
        ld = ad.loader(ds if (r0, r1) == (0, len(ds)) else Subset(ds, range(r0, r1)), ad.mc_batch)
        half, drs, halves, done = S // 2, [], [], 0
        for i, (x, _) in enumerate(ld, start=b0):
            x = x.to(dev, non_blocking=True)
            cols = None if top is None else top[r0 + done:r0 + done + len(x)].to(dev)
            seed_draws(sampler, batch_seed(REF_STREAM, i))
            dr, acc, ent = None, [0.0, 0.0], [0.0, 0.0]
            for s in range(S):
                with sampler.draw():
                    p = heads.probs(ad.head, net(x))
                kept = p if cols is None else p.gather(1, cols)
                if dr is None:
                    dr = torch.empty(len(x), S, kept.shape[-1], dtype=torch.float16, device=dev)
                dr[:, s] = kept.half()
                acc[s // half], ent[s // half] = acc[s // half] + p, ent[s // half] + heads.entropy(ad.head, p)
            drs.append(dr.cpu().numpy())
            halves.append(torch.stack([heads.entropy(ad.head, acc[k] / half) - ent[k] / half for k in (0, 1)]).cpu())
            done += len(x)
            CF._progress(f"refdraws {ad.model} seed {seed} rows [{r0}, {r1})", i - b0, b1 - b0, done, r1 - r0, S,
                t0)
        if done != r1 - r0:
            raise RuntimeError(f"refdraws: {done} rows captured, the range holds {r1 - r0}")
        arrays = {"draws": np.concatenate(drs), "half_mi": torch.cat(halves, 1).numpy()}
        if shard[1] == 1:
            CF.write_refdraws(ad, seed, ids, top, arrays)
            print(f"refdraws: {done} test rows, MC-{S} [{(time.time() - t0) / 60:.1f} min] -> {dest}", flush=True)
            return
        cli.save_npz(part, rows=np.array([r0, r1]), **arrays,
            NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag())
        print(f"refdraws: rows [{r0}, {r1}) [{(time.time() - t0) / 60:.1f} min] -> {part.name}", flush=True)
    parts = [CF._shard_path(dest, (k, shard[1])) for k in range(shard[1])]
    if not all(f.exists() for f in parts):
        print(f"refdraws: {sum(f.exists() for f in parts)} of {shard[1]} shards done, the last one merges", flush=True)
        return
    lock = dest.with_name(f"{dest.stem}.merge.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"refdraws: {lock.name} held, another shard merges", flush=True)
        return
    os.write(fd, json.dumps({"pid": os.getpid(), "host": os.uname().nodename}).encode())
    os.close(fd)
    CF.merge_refdraws(ad, seed, ids, top, parts)
    lock.unlink()


def merge(ad: ModelAdapter, seed: int, dev: torch.device, steps: tuple = ("teacher", "test")) -> None:
    """The shard files of the steps (the teacher's, the test's, the curve's) -> exactly the unsharded files; the shard
    files are deleted. A ported model's steps are the curve's alone (curve_shards: --steps merge after curve
    --shard)."""
    t0 = time.time()
    if "curve" in steps:
        dest = ad.indep_curve_path(seed)
        if dest.exists():
            print(f"merge: {dest} exists, skipping", flush=True)
        else:
            out, parts = CF._load_shards(dest.with_suffix(".npz"))
            CF.shards_noise(parts)
            write_curve(ad, seed, {k: [torch.from_numpy(a) for a in v] for k, v in out.items()}, dev, t0)
            for f in parts:
                f.unlink()
        if steps == ("curve",):
            return
    dest = ad.own_teacher_path(seed)
    if "teacher" in steps and CF.teacher_done(ad, dest):
        print(f"merge: {dest} exists, skipping", flush=True)
    elif "teacher" in steps:
        out, parts = CF._load_shards(dest)
        CF.shards_noise(parts)
        CF.write_teacher(ad, seed, dest, out, t0)
        for f in parts:
            f.unlink()
    if "test" not in steps:
        return
    if ad.testref_path(seed).exists() and ad.curve_path(seed).exists():
        print(f"merge: {ad.testref_path(seed)} exists, skipping", flush=True)
        return
    out, parts = CF._load_shards(ad.testref_path(seed))
    CF.shards_noise(parts)
    write_test(ad, seed, {k: [torch.from_numpy(a) for a in v] for k, v in out.items()}, dev, t0)
    for f in parts:
        f.unlink()


def missing_inputs(ad: ModelAdapter, seed: int) -> list[str]:
    """The capture's preflight: the network, or "no capture step" on an adapter without one."""
    return ["no capture step (see its adapter)"] if not ad.capture_steps else cli.missing(ad, seed, ["network"])


def main() -> None:
    p = cli.parser(__doc__)
    p.add_argument("--steps", nargs="+", default=list(STEPS), choices=[*STEPS, "merge", "val_teacher", "curve",
        "head_inputs"])
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("K", "N"),
        help="teacher / test / curve: only the batches i %% N == K, into _shard<K>of<N> files (then --steps merge); "
            "refdraws: the K-th of N contiguous batch ranges, the last shard merges")
    p.add_argument("--native_out", default=None, help="verify the native capture of a ported model: teacher / test "
        "/ draws / merge write under <native_out>/<model>/ (REPO-relative or absolute), never into the report dir")
    p.add_argument("--gpus", type=int, default=1, help="processes under torchrun, one GPU each: process k runs shard "
        "(k, N) of every step that shards, and rank 0 merges (run_steps)")
    p.add_argument("--ref_draws", type=int, default=None, help="test: the reference's MC draws (default: the "
        "adapter's ref_draws, 256); the files carry the count in their names (test_ref_seed<N>_mc<S>*), so a larger "
        "reference sits beside the default one")
    args = p.parse_args()
    shard = tuple(args.shard)
    if shard[1] > 1 and not (set(args.steps) <= {"teacher", "test", "curve"} or args.steps == ["refdraws"]):
        p.error("--shard runs teacher / test / curve, or refdraws alone; merge, draws and port run unsharded")
    if shard[1] > 1 and args.gpus > 1:
        p.error("--shard K N and --gpus N: one or the other")
    from cvp.pipeline.run import elsewhere  # here: run imports this module

    todo = elsewhere(cli.units(args), "cvp.pipeline.capture")   # the LLMs: this command in their own venvs
    if not todo:
        return
    if args.ref_draws is not None:
        if set(args.steps) - {"test", "merge"}:
            p.error("--ref_draws applies to the test step (and its merge) only")
        for ad, _ in todo:
            ad.ref_draws = args.ref_draws
    if cli.multi_gpu(args.gpus, todo, "cvp.pipeline.capture"):
        return
    dev = cli.require_exact_fp32()
    gaps = cli.preflight(args, todo, missing_inputs)
    todo = [(ad, s) for ad, s in todo if (ad.model, s) not in gaps]
    if args.native_out:
        for ad in {ad.model: ad for ad, _ in todo}.values():
            native(ad, args.native_out)
    t0 = time.time()
    for k, (ad, seed) in enumerate(todo):
        print(f"\n##### [{k + 1}/{len(todo)}] {ad.model} seed {seed} [{(time.time() - t0) / 60:.1f} min elapsed]",
            flush=True)
        run_steps(ad, seed, args.steps, dev, shard, ported="port" in ad.capture_steps and not args.native_out)
    cli.skip_summary(gaps)
    ddp.shutdown()


def run_steps(ad: ModelAdapter, seed: int, steps, dev, shard: tuple = (0, 1), ported: bool | None = None,
        dry: bool = False) -> None:
    """The requested steps the adapter runs (a ported model: its capture_steps and curve; else every step but PORTED);
    ported None: from the adapter, dry: print them only (cvp.pipeline.run --steps capture). Under --gpus N process k
    runs shard (k, N) of teacher, test, val_teacher, curve and refdraws, and rank 0 merges them and runs port, merge
    and draws alone; every step ends at a barrier."""
    ported = "port" in ad.capture_steps if ported is None else ported
    steps = [s for s in steps if (s in (*ad.capture_steps, "curve", "merge") if ported else s not in PORTED)]
    ms, n_curve = curve_plan(ad)
    shown = f" (MC-m curve m = {ms} from {n_curve} draws)" if {"test", "curve"} & set(steps) else ""
    print(f"  capture {ad.model} seed {seed}: steps {steps}{shown}", flush=True)
    if dry:
        return
    n = ddp.world_size()
    if n > 1:
        shard = (ddp.rank(), n)
    for step in steps:
        if step == "refdraws":
            refdraws(ad, seed, dev, shard)
        elif step in ("teacher", "test", "val_teacher", "curve"):
            on = ad.on_val() if step == "val_teacher" else ad
            {"teacher": teacher, "test": test, "val_teacher": teacher, "curve": curve}[step](on, seed, dev, shard)
            if n > 1:
                ddp.barrier()
                if ddp.is_main():
                    merge(on, seed, dev, (step,) if step in ("test", "curve") else ("teacher",))
        elif step == "head_inputs":   # an LLM's head-input cache (adapters/llm.py, methods/hybrid_cache.py)
            ad.head_inputs(seed, dev)
        elif ddp.is_main():
            on = partial(merge, ad, steps=("curve",)) if ported else partial(merge, ad)
            {"port": ad.port, "merge": on, "draws": partial(draws, ad)}[step](seed, dev)
        ddp.barrier()


if __name__ == "__main__":
    main()
