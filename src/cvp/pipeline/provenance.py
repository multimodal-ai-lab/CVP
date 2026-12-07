"""The provenance record of every file that cvp.pipeline writes, and the diff of two records.

record(writer, ...) returns one flat dict: the code (CODE), the torch and CUDA versions, the GPU,
NVIDIA_TF32_OVERRIDE, the noise mode, and what the writer passes under the prefixes seed., stream., input., draws. and
protocol.. An input is its path relative to the repo root (rel) and its size; a record holds no absolute path. A fit
file and a report row hold it under "provenance", a report merges it into its "provenance", and a capture npz or curve
json holds it under "provenance" (in an npz as a JSON string). current(d) maps the records of older files to the
current fields, and diff(a, b) prints the fields in which two records differ. The CLI compares two fit .pt, capture
.npz or report .json files (--method: one report row); a file without a record is compared by its scalar fields.

    uv run -m cvp.pipeline.provenance <file_a> <file_b> [--method NAME]
"""
import argparse
import json
import os
import subprocess
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from cvp.evaluation import names
from cvp.pipeline import config
from cvp.pipeline.config import REPO


def code() -> dict:
    """{commit, dirty}: HEAD of the repo whose root is REPO and whether `git status` lists a change in src/. Both are
    None where git is missing or REPO is not a repo root (a copy of the code inside another repo): provenance never
    stops a run."""
    def git(*args) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout
    try:
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != REPO.resolve():
            return {"commit": None, "dirty": None}
        commit = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--", "src").strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


CODE = code()   # at import: the code that this process runs, even when the tree changes before a file is written


def flatten(d: Mapping, prefix: str = "") -> dict:
    """{"a.b": value} of a nested mapping, keys joined with "."; tuples become lists, numpy scalars Python numbers."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out |= flatten(v, key)
        else:
            out[key] = v.item() if isinstance(v, np.generic) else list(v) if isinstance(v, tuple) else v
    return out


def rel(path) -> str:
    """path relative to REPO, compared by name (symlinks are not resolved): "results/x/y.npz", or for a file in a
    sibling repo of the workspace REPO.parent "../ivon-experiments/z.pt". Raises ValueError for a path outside the
    workspace."""
    p = Path(os.path.abspath(path))
    if not p.is_relative_to(REPO.parent):
        raise ValueError(f"provenance: {path} is outside the workspace {REPO.parent.name}/")
    return os.path.relpath(p, REPO)


SIBLINGS = {p.name for p in (config.IVON_EXPERIMENTS, config.UNILM_IVON, config.IVON_LORA, config.BAYESIAN_PEFT)}
DROPPED = ("host", "cudnn", "dirty_diff")   # fields of older records that record() no longer writes


def old_path(path: str) -> str:
    """An older record's absolute input path as rel() writes it: rel() for a path in this workspace; on another
    machine the part after the first folder named like REPO, or "../" and the part from the first sibling repo's
    folder. Any other path is returned as it is."""
    p = Path(path)
    if not p.is_absolute():
        return path
    if p.is_relative_to(REPO.parent):
        return rel(p)
    for i, part in enumerate(p.parts):
        if part == REPO.name:
            return "/".join(p.parts[i + 1:])
        if part in SIBLINGS:
            return "/".join(("..", *p.parts[i:]))
    return path


def current(d):
    """d with every record in it (a mapping that holds "writer", at any depth) under the current fields: an older
    record's input.<role>.path becomes input.<role> (old_path), and its DROPPED and *.mtime_ns fields go. Other
    values are returned as they are."""
    if not isinstance(d, Mapping):
        return d
    rec, out = "writer" in d, {}
    for k, v in d.items():
        if rec and (k in DROPPED or k.endswith(".mtime_ns")):
            continue
        if rec and k.startswith("input.") and k.endswith(".path"):
            k, v = k.removesuffix(".path"), old_path(v)
        out[k] = current(v)
    return out


def checkpoint(ad, seed: int) -> dict:
    """{"network": the adapter's checkpoint} where it is one file; {} where it is a folder or a path that the twin
    resolves itself (the spec models)."""
    p = Path(ad.checkpoint(seed))
    return {"network": p} if p.is_file() else {}


def record(writer: str, seeds: Mapping | None = None, streams: Mapping | None = None, inputs: Mapping | None = None,
        draws: Mapping | None = None, protocol: Mapping | None = None) -> dict:
    """The flat record of one written file. inputs maps a role to a file the writer read: input.<role> is its path
    relative to the repo root (rel) and input.<role>.size its size (a missing file raises). The other arguments are
    copied under their prefix."""
    out = {"writer": writer, **CODE, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "NVIDIA_TF32_OVERRIDE": config.tf32(), "noise": config.NOISE}
    for prefix, d in (("seed", seeds), ("stream", streams), ("draws", draws), ("protocol", protocol)):
        out |= flatten(d or {}, prefix)
    for role, p in (inputs or {}).items():
        out |= {f"input.{role}": rel(p), f"input.{role}.size": Path(p).stat().st_size}
    return out


def diff(a: Mapping, b: Mapping) -> list[str]:
    """Print every field in which the flattened a and b differ, their records under the current fields (current: an
    older file compares with a new one; an absent field prints as <missing>); return the keys."""
    fa, fb, gap = flatten(current(a)), flatten(current(b)), "<missing>"
    keys = [k for k in sorted(fa.keys() | fb.keys()) if fa.get(k, gap) != fb.get(k, gap)]
    for k in keys:
        print(f"  {k}: {fa.get(k, gap)!r}  |  {fb.get(k, gap)!r}", flush=True)
    if not keys:
        print("  no differences", flush=True)
    return keys


def _shown(v):
    """A tensor or array as its shape and dtype, so that two files compare by their fields, not their data."""
    if isinstance(v, torch.Tensor | np.ndarray):
        return f"{type(v).__name__}{tuple(v.shape)} {v.dtype}"
    if isinstance(v, Mapping):
        return {k: _shown(x) for k, x in v.items()}
    return v


def _npz(path: Path) -> dict:
    """An npz's 0-d fields as values (the "provenance" JSON as a dict) and its arrays as shape and dtype, read from the
    array headers only."""
    out = {}
    with zipfile.ZipFile(path) as zf, np.load(path) as z:
        for name in zf.namelist():
            with zf.open(name) as f:
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else \
                    np.lib.format.read_array_header_2_0
                shape, _, dtype = read(f)
            key = name.removesuffix(".npy")
            out[key] = z[key].item() if shape == () else f"array{shape} {dtype}"
    if "provenance" in out:
        out["provenance"] = json.loads(out["provenance"])
    return out


def load(path: Path, method: str | None = None) -> dict:
    """The fields to compare of one file: a fit .pt (tensors as shapes), a capture .npz (_npz), a report .json's
    "provenance" and top-level scalars, or with method that report's row (its key under the current names,
    names.report)."""
    if method is not None and path.suffix != ".json":
        raise SystemExit(f"--method reads a report .json, not {path.name}")
    if path.suffix == ".pt":
        return _shown(torch.load(path, map_location="cpu", weights_only=False))
    if path.suffix == ".npz":
        return _npz(path)
    rep = json.loads(path.read_text())
    if method is not None:
        rows = names.report(rep)["methods"]
        if method not in rows:
            raise SystemExit(f"{path.name}: no row {method!r}")
        return rows[method]
    return {k: v for k, v in rep.items() if k == "provenance" or not isinstance(v, dict | list)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs=2, type=Path, help="two fit .pt, capture .npz or report .json files")
    p.add_argument("--method", default=None, help="compare this row of two reports")
    args = p.parse_args()
    a, b = args.files
    print(f"{a} | {b}" + (f" (row {args.method})" if args.method else ""), flush=True)
    keys = diff(load(a, args.method), load(b, args.method))
    print(f"{len(keys)} fields differ", flush=True)


if __name__ == "__main__":
    main()
