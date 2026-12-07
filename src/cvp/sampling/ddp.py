"""Multi-GPU support (torchrun data parallelism): the process group, rank-contiguous work and the gathers.

`cvp.pipeline.run --gpus N` and `cvp.pipeline.capture --gpus N` re-execute themselves under torchrun (`relaunch`),
then `ddp_init` starts the process group. A rank takes a contiguous share of the batches or chunks (`span`, `chunks`)
and `rows` joins every rank's per-row parts in rank order on every rank. The older evaluation loops shard with
`PaddedDistributedSampler`, draw with `rank_seed` and merge with `merge_ranks`.
Every function is a no-op in a single process, so a run without torchrun stays unchanged.

Usage: `for i in chunks(n, c): parts.append(f(x[i:i + c]))`; `out = torch.cat(rows(parts))`.
"""
import datetime
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def ddp_init() -> tuple[int, int]:
    """Init the process group from the torchrun env; no-op single-process.

    Call BEFORE building loaders — the eval-loader helpers pick the distributed
    sampler by checking ``dist.is_initialized()``. Returns (rank, world_size).

    Non-main ranks get their stdout swallowed so the task log carries one copy
    of every print (FlatSampler summaries, ctx setup, progress), and their library logging below ERROR and their
    progress bars (TQDM_DISABLE) are off. stderr stays live on every rank: tracebacks must never disappear.
    A collective waits up to TIMEOUT: rank 0 alone merges captures and writes reports meanwhile.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", device_id=torch.device(f"cuda:{local_rank}"), timeout=TIMEOUT)
    if dist.get_rank() != 0:
        sys.stdout.flush()
        sys.stdout = open(os.devnull, "w")
        logging.disable(logging.WARNING)
        os.environ["TQDM_DISABLE"] = "1"
    return dist.get_rank(), world


def relaunch(n: int, module: str) -> bool:
    """Run `python -m module` with this process's arguments under torchrun with n processes on this node and return
    True; False for n = 1 or inside that torchrun. Raises inside a torchrun of another size. Each process keeps this
    process's CPU thread count (torchrun's default is 1): a CPU reduction then sums as in one process."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if n == 1 or world == n:
        return False
    if world != 1:
        raise RuntimeError(f"{n} processes asked inside a torchrun of {world}")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", "-m",
        module, *sys.argv[1:]], check=True, env=os.environ | {"OMP_NUM_THREADS": str(torch.get_num_threads())})
    return True


TIMEOUT = datetime.timedelta(hours=3)   # a collective's wait (ddp_init)


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def bcast(obj):
    """Broadcast a picklable object from rank 0 (identity single-process).

    Use for every filesystem-derived decision (skip-this-alpha, open-alpha lists):
    ranks racing other jobs on the same directory must not diverge, or the next
    collective deadlocks.
    """
    if world_size() == 1:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def shutdown() -> None:
    """Sync and tear down the process group (no-op single-process)."""
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def span(n: int) -> range:
    """This rank's contiguous share [k n / N, (k + 1) n / N) of n units (batches, chunks); range(n) in one process."""
    k, w = rank(), world_size()
    return range(k * n // w, (k + 1) * n // w)


def chunks(n: int, c: int) -> range:
    """The starts of this rank's chunks of c rows out of n rows (span of the ceil(n / c) chunks); range(0, n, c) in one
    process."""
    s = span(math.ceil(n / c))
    return range(s.start * c, min(s.stop * c, n), c)


def gather(obj) -> list:
    """[the obj of rank 0, of rank 1, ...] on every rank (torch.distributed.all_gather_object); [obj] in one process."""
    if world_size() == 1:
        return [obj]
    out = [None] * world_size()
    dist.all_gather_object(out, obj)
    return out


def rows(parts: list) -> list:
    """Every rank's row-ordered parts of its span, joined in rank order on every rank; parts itself in one process.
    Tensors travel on the CPU (a CUDA tensor would arrive on its sender's device)."""
    if world_size() == 1:
        return parts
    return [p for ps in gather([p.cpu() if torch.is_tensor(p) else p for p in parts]) for p in ps]


def rank_seed(base_seed: int) -> int:
    """Per-rank draw seed: fresh weight draws on every rank, stable across alphas.

    The rank-to-shard assignment stays fixed across alphas, so the common random numbers of an alpha
    comparison survive the sharding.
    """
    return base_seed + 10_000 * rank()


def merge_ranks(stem: Path | str, qids: np.ndarray,
                arrays: dict[str, np.ndarray]):
    """Concatenate per-rank (qids, arrays) onto rank 0 via rank-local npz files.

    Single-process: returns the inputs unchanged. Multi-process: every rank writes
    ``<stem>.rank<r>.npz`` and returns ``(None, None)`` except rank 0, which
    returns the rank-order concatenation (pad/overlap duplicates still included —
    the caller's qid dedup removes them). The rank files are deleted before return.
    The merge uses files, not collectives, because the arrays can be GBs and the filesystem is shared.
    """
    if world_size() == 1:
        return qids, arrays
    rank_path = Path(f"{stem}.rank{rank()}.npz")
    np.savez(rank_path, _qids=qids, **arrays)
    barrier()                                    # all rank files on disk
    if not is_main():
        barrier()                                # wait for rank 0 to read + delete
        return None, None
    qid_parts, parts = [], {}
    for r in range(world_size()):
        path = Path(f"{stem}.rank{r}.npz")
        with np.load(path) as z:
            qid_parts.append(z["_qids"])
            for key in z.files:
                if key != "_qids":
                    parts.setdefault(key, []).append(z[key])
        path.unlink()
    barrier()
    return (np.concatenate(qid_parts),
            {key: np.concatenate(vals) for key, vals in parts.items()})
