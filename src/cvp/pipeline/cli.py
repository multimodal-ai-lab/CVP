"""What every method script of the pipeline shares: CLI narrowing (--models / --seeds), the input preflight, exact
fp32, atomic writes, the --gpus N start (multi_gpu).

Inputs (a misconfigured run must not look successful): a run with an explicit --models or
--seeds raises (non-zero exit) before any work when a requested (model, seed) lacks an input, listing every missing
file, or when a requested model knows none of the requested seeds; only a bare run (neither flag) skips such units and
prints what it skipped at the end (skip_summary)."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from cvp.evaluation import reports
from cvp.pipeline import adapters, config
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.sampling import ddp

# Import-time settings: the inductor FX graph cache, strict fp32 in cuDNN and cuBLAS
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def parser(doc: str) -> argparse.ArgumentParser:
    """--models / --seeds narrow the bare run (every registered model, each adapter's seeds)."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=None, choices=adapters.ids(), help="default: every model")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: each adapter's seeds")
    return p


def units(args) -> list[tuple[ModelAdapter, int]]:
    """(adapter, seed) of every model of --models and seed of --seeds that the adapter knows; an explicit model that
    knows none of the requested seeds raises."""
    out, none = [], []
    for m in args.models or adapters.ids():
        ad = adapters.get(m)
        mine = ad.seeds if args.seeds is None else [s for s in args.seeds if s in ad.seeds]
        if not mine and args.models is not None:
            none.append(f"{m} (seeds {list(ad.seeds)})")
        out += [(ad, s) for s in mine]
    if none:
        raise SystemExit(f"--seeds {args.seeds}: no requested seed for {none}")
    return out


def explicit(args) -> bool:
    """--models or --seeds given: every requested unit must have its inputs."""
    return args.models is not None or args.seeds is not None


def input_path(ad: ModelAdapter, seed: int, role: str) -> Path:
    if role == "report":
        return reports.report_path(ad.model, seed)
    return {"network": ad.checkpoint, "teacher": ad.teacher_path, "val_teacher": ad.val_teacher_path,
        "test_ref": ad.testref_path, "curve": ad.curve_path, "draws": ad.draws_path}[role](seed)


def missing(ad: ModelAdapter, seed: int, roles) -> list[str]:
    """The inputs (input_path roles; a method's are Method.needs) that (model, seed) lacks: file names, the network its
    full path."""
    out = []
    for role in dict.fromkeys(roles):
        p = input_path(ad, seed, role)
        if not p.exists():
            out.append(str(p) if role == "network" else p.name)
    return out


def preflight(args, todo, missing) -> dict:
    """{(model, seed): [missing inputs]} of the units in todo (missing(ad, seed) -> list of names); an explicit run
    raises listing all of them, a bare run returns them to skip."""
    gaps = {}
    for unit in todo:
        ad, seed = unit[0], unit[1]
        m = missing(ad, seed)
        if m:
            gaps[(ad.model, seed)] = m
    if gaps and explicit(args):
        lines = "\n".join(f"  {model} seed {seed}: {m}" for (model, seed), m in gaps.items())
        raise SystemExit(f"{len(gaps)} requested (model, seed) without their inputs:\n{lines}")
    return gaps


def skip_summary(gaps: dict) -> None:
    """The bare run's closing list of the units it skipped for missing inputs."""
    if gaps:
        print(f"\nSKIPPED {len(gaps)} (model, seed) without their inputs (a bare run; --models / --seeds would fail):",
            flush=True)
        for (model, seed), m in gaps.items():
            print(f"  {model} seed {seed}: {m}", flush=True)


def multi_gpu(n: int, todo, module: str) -> bool:
    """--gpus n > 1: True when this process re-ran `module` under torchrun with n processes (the caller returns); inside
    that torchrun it starts the process group (ddp.ddp_init) and returns False. Raises SystemExit under NOISE "cuda"
    (its draws follow the call order, not the row) and for a model that loads in its own venv (the LLMs)."""
    if n == 1:
        return False
    if config.NOISE != "counter":
        raise SystemExit(f"--gpus {n}: NOISE {config.NOISE!r} draws in call order; only 'counter' splits across GPUs")
    own = sorted({ad.model for ad, _ in todo if ad.venv is not None})
    if own:
        raise SystemExit(f"--gpus {n}: {own} load in their own venv, one process only")
    if ddp.relaunch(n, module):
        return True
    ddp.ddp_init()
    return False


def require_exact_fp32() -> torch.device:
    """The GPU, in true fp32: a site setting may set NVIDIA_TF32_OVERRIDE=1 (TF32 in every GEMM / conv); every capture, fit
    and score of the pipeline ran with NVIDIA_TF32_OVERRIDE=0."""
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("set NVIDIA_TF32_OVERRIDE=0 (exact fp32; a site setting may turn TF32 on)")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda")


def save_npz(dest: Path, **arrays) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    tmp.rename(dest)


def save_pt(dest: Path, obj) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".tmp{os.getpid()}.pt")
    torch.save(obj, tmp)
    tmp.rename(dest)
