"""The capture file formats: the shard files of a sharded step and their merge checks, the train teacher file, the
refdraws file and its shard merge, the curve JSON writer and a capture file's provenance record; plus the progress line
of the sampling loops and the CNNs' MC batch per dataset. The sampling loops are in cvp.pipeline.capture.
_write_teacher's default s_samples is adapters.base.S_MC (256).
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from cvp.pipeline import config, provenance as PV
from cvp.pipeline.adapters.base import S_MC, ModelAdapter
from cvp.pipeline.config import REF_STREAM, TEACHER_STREAM, noise_of, noise_tag

BATCH       = {"cifar10": 1000, "cifar100": 1000, "tinyimagenet": 500}   # no-grad MC batch

PRINT_EVERY = 5                      # progress line every this many batches
META = ("noise",)                    # a shard file's 0-d fields (_save_shard's meta), not per-batch arrays


def _progress(tag: str, i: int, n_batches: int, done: int, n_total: int, draws: int, t0: float) -> None:
    if (i + 1) % PRINT_EVERY and i + 1 != n_batches:
        return
    el = time.time() - t0
    print(f"  {tag}: {done}/{n_total} ({100 * done / n_total:.1f}%)  {done * draws / el:.0f} passes/s  "
        f"[{el / 60:.1f} min elapsed, ETA {el / done * (n_total - done) / 60:.1f} min]", flush=True)


def _save(dest, **arrays) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    tmp.rename(dest)


def _shard_path(dest: Path, shard: tuple[int, int]) -> Path:
    return dest.with_name(f"{dest.stem}_shard{shard[0]}of{shard[1]}.npz")


def _save_shard(part: Path, out: dict, mine: list[int], n_batches: int, **meta) -> None:
    """One shard's per-batch outputs, concatenated in its batch order, with the batch indices and lengths; meta: 0-d
    fields (META, e.g. the noise mode)."""
    lens = [len(a) for a in next(iter(out.values()))]
    _save(part, batch_index=np.array(mine, dtype=np.int64), batch_len=np.array(lens, dtype=np.int64),
        n_batches=n_batches, **meta, **{k: np.concatenate([np.asarray(a) for a in v]) for k, v in out.items()})
    print(f"shard: {len(mine)} of {n_batches} batches -> {part}", flush=True)


def _load_shards(dest: Path) -> tuple[dict[str, list[np.ndarray]], list[Path]]:
    """Every key's per-batch arrays in batch-index order, from the _shard<k>of<n> files next to dest, and those files.
    Fails on no shard, disagreeing shard counts, a missing or duplicate shard or batch."""
    pat = re.compile(rf"{re.escape(dest.stem)}_shard(\d+)of(\d+)\.npz")
    parts = {(int(m[1]), int(m[2])): f for f in dest.parent.glob(f"{dest.stem}_shard*of*.npz")
        if (m := pat.fullmatch(f.name))}
    if not parts:
        raise FileNotFoundError(f"neither {dest} nor its {dest.stem}_shard<k>of<n>.npz files exist")
    ns = {n for _, n in parts}
    if len(ns) != 1:
        raise RuntimeError(f"{dest.stem}: shard files of different shard counts {sorted(parts)}")
    n = ns.pop()
    if sorted(k for k, _ in parts) != list(range(n)):
        raise RuntimeError(f"{dest.stem}: shards {sorted(set(range(n)) - {k for k, _ in parts})} of {n} missing")
    batches, n_batches = {}, set()
    for f in parts.values():
        with np.load(f) as z:
            keys = [k for k in z.files if k not in ("batch_index", "batch_len", "n_batches", *META)]
            cuts = np.cumsum(z["batch_len"])[:-1]
            split = {k: np.split(z[k], cuts) for k in keys}
            n_batches.add(int(z["n_batches"]))
            for j, i in enumerate(z["batch_index"].tolist()):
                if i in batches:
                    raise RuntimeError(f"{dest.stem}: batch {i} in two shards")
                batches[i] = {k: split[k][j] for k in keys}
    if len(n_batches) != 1 or sorted(batches) != list(range(n_batches.pop())):
        raise RuntimeError(f"{dest.stem}: the shards hold batches {sorted(batches)}, not 0 ... n_batches - 1")
    return {k: [batches[i][k] for i in range(len(batches))] for k in batches[0]}, list(parts.values())


def _write_teacher(dest: Path, out: dict[str, list[np.ndarray]], t0: float, s_samples: int = S_MC, **extra) -> None:
    arr = {k: np.concatenate(v) for k, v in out.items()}
    map_acc = 100 * arr.pop("map_correct").mean()
    ids, L = arr.pop("question_id"), arr.pop("labels")
    mc_acc = 100 * (arr["probs"].argmax(-1) == L).mean()
    n_zero = int((arr["logit_var"] <= 0).sum())
    _save(dest, question_id=ids.astype(np.int64), labels=L.astype(np.int64), **arr,
        s_samples=s_samples, stream=TEACHER_STREAM, split="train", logit_normalisation="log_softmax",
        NVIDIA_TF32_OVERRIDE=config.tf32(), **extra)
    print(f"teacher: {len(L)} train images, MC-{s_samples}; train acc (diagnostic) MAP {map_acc:.2f} MC {mc_acc:.2f}; "
        f"{n_zero} zero logit variances; [{(time.time() - t0) / 60:.1f} min] -> {dest}", flush=True)


def teacher_done(ad: ModelAdapter, dest) -> bool:
    """A complete teacher: it holds the official Proxy-EnD2 statistic (older ones store the MI as `mkl`); the sigmoid
    head has none."""
    return dest.exists() and (ad.head == "sigmoid" or "mkl_official" in np.load(dest).files)


def provenance(ad: ModelAdapter, seed: int, step: str, streams: dict, draws: dict, **inputs) -> dict:
    """A capture file's provenance record: the network, the other files the step read, its streams and draws, the
    per-batch seeding."""
    return PV.record(f"capture.{step}", {"seed": seed}, streams, PV.checkpoint(ad, seed) | inputs, draws,
        {"batch": ad.mc_batch, "batch_seed": "stream * 1_000_003 + batch index", "sampler_rng": config.sampler_rng()})


def write_teacher(ad: ModelAdapter, seed: int, dest, out: dict[str, list[np.ndarray]], t0: float) -> None:
    """The softmax teacher file (_write_teacher), or the sigmoid head's file: the arrays of sigmoid_teacher_batch,
    logit_normalisation "none" (raw logits: student_models.RawLogitMoments), map_score the MAP's mean soft VQA score."""
    S = ad.teacher_draws
    prov = json.dumps(provenance(ad, seed, "teacher", {"teacher": TEACHER_STREAM}, {"teacher": S}))
    if ad.head != "sigmoid":
        _write_teacher(dest, out, t0, s_samples=S, **noise_tag(), provenance=prov)
        return
    arr = {k: np.concatenate(v) for k, v in out.items()}
    map_score = 100 * arr.pop("map_correct").mean()
    _save(dest, **arr, s_samples=S, stream=TEACHER_STREAM, split="train", logit_normalisation="none",
        NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag(), provenance=prov)
    print(f"teacher: {len(arr['probs'])} train questions, MC-{S}; MAP VQA score (diagnostic) {map_score:.2f}; "
        f"{int((arr['logit_var'] <= 0).sum())} zero logit variances; [{(time.time() - t0) / 60:.1f} min] -> {dest}",
        flush=True)


def write_json(dest, obj: dict) -> None:
    tmp = dest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(dest)


def write_refdraws(ad: ModelAdapter, seed: int, ids: np.ndarray, top, arrays: dict) -> None:
    """The refdraws file: question_id, draws [N, S, K or TOP_K] float16, half_mi [2, N] (+ top_answers)."""
    S = ad.ref_draws   # the adapter's MC count (adapters/base.py "MC")
    extra = {} if top is None else {"top_answers": top.numpy().astype(np.int32)}
    _save(ad.draws_path(seed), question_id=ids, draws=arrays["draws"], half_mi=arrays["half_mi"], **extra,
        s_samples=S, stream=REF_STREAM, batch=ad.mc_batch, independent_of_reference=True,
        NVIDIA_TF32_OVERRIDE=config.tf32(), **noise_tag(),
        provenance=json.dumps(provenance(ad, seed, "refdraws", {"reference": REF_STREAM}, {"reference": S},
        test_ref=ad.testref_path(seed))))


def merge_refdraws(ad: ModelAdapter, seed: int, ids: np.ndarray, top, parts: list) -> None:
    """The shard files (in shard order) -> exactly the unsharded refdraws file; refuses rows that do not tile the test
    set, mixed TF32 settings or noise; the shard files are deleted."""
    rows, tf32, noise, drs, halves = [], set(), set(), [], []
    for f in parts:
        with np.load(f) as z:
            rows.append(tuple(z["rows"].tolist()))
            tf32.add(str(z["NVIDIA_TF32_OVERRIDE"]))
            noise.add(noise_of(z))
            drs.append(z["draws"])
            halves.append(z["half_mi"])
    starts = [0] + [r[1] for r in rows[:-1]]
    if [r[0] for r in rows] != starts or rows[-1][1] != len(ids) or len(tf32) != 1 or noise != {config.NOISE}:
        raise RuntimeError(f"refdraws merge: shard rows {rows} do not tile {len(ids)} rows, or TF32 {tf32} / noise "
            f"{noise} differ (NOISE {config.NOISE!r})")
    if tf32.pop() != config.tf32():
        raise RuntimeError("refdraws merge: the shards ran with another NVIDIA_TF32_OVERRIDE than this process")
    write_refdraws(ad, seed, ids, top, {"draws": np.concatenate(drs), "half_mi": np.concatenate(halves, 1)})
    for f in parts:
        f.unlink()
    print(f"refdraws: merged {len(parts)} shards ({len(ids)} rows) -> {ad.draws_path(seed)}", flush=True)


def shards_noise(parts: list) -> None:
    """Raise unless every shard file was drawn under config.NOISE (the merged file carries this process's mode)."""
    modes = set()
    for f in parts:
        with np.load(f) as z:
            modes.add(noise_of(z))
    if modes != {config.NOISE}:
        raise RuntimeError(f"merge: shards drawn with noise {sorted(modes)}, NOISE is {config.NOISE!r}")
