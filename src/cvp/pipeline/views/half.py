"""The half view: a model scored on half B of its test set, for the fits on half A (the fit data "testa").

view(ad, "b") is the adapter copy whose test set is half B of adapters.base.halve_test, its rows renumbered
0..n_B - 1 in test order. write(ad, seed) puts its files into <report dir>/halfb/: the stored test reference and its draws
restricted to half B, an empty MC-m curve, and halves_seed<N>.json with the test ids of both halves. The view is
unlabelled (fidelity, the energy distance and rho_MI). The fits are the model's own. Its reports are <name>_halfb
(views.report_name), the only reports that may hold an _on-testa row (reports.half_b_only).

    uv run -m cvp.pipeline.views.half --models cifar10_resnet20_ivon --seeds 0
    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --view half:b --steps score --report fitset
"""
import argparse
import json
import os

import numpy as np
from torch.utils.data import Subset

from cvp.evaluation import names, reports
from cvp.pipeline import adapters, views
from cvp.pipeline.adapters.base import HALF_SEED, halve_test
from cvp.pipeline.config import REF_STREAM

NO_CURVE = ((), 0)   # the view's MC-m curve: none


def rows(ad, seed: int) -> np.ndarray:
    """The test rows of half B of the model's test set (ad: the model's adapter)."""
    return halve_test(len(ad.test_set(seed)))[1]


def view(ad, arg: str):
    """The adapter copy of half `arg` ("b"; module docstring)."""
    if arg != "b":
        raise ValueError(f"half view {arg!r}: only half b is scored (half a is the fit data testa)")
    return views.derive(ad, views.View(reports.HALF_B, False, REF_STREAM, NO_CURVE),
        test_images=lambda seed: Subset(ad.test_images(seed), rows(ad, seed).tolist()),
        test_ids=lambda seed: ad.test_ids(seed)[rows(ad, seed)])


def restrict(path, out, b: np.ndarray, n: int) -> None:
    """Write npz `path` to `out` with every array's first axis of length n restricted to the rows b (atomic)."""
    with np.load(path) as z:
        arrays = {}
        for k in z.files:
            v = z[k]
            axis = next((i for i, d in enumerate(v.shape) if d == n), None)
            arrays[k] = v if axis is None else np.take(v, b, axis=axis)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, out)


def write(ad, seed: int) -> None:
    """Write the view's files from the model's test reference and draws (module docstring). An existing halves file
    must hold today's halves (raises otherwise); then the files stay as they are."""
    a, b = halve_test(len(ad.test_set(seed)))
    ids = ad.test_ids(seed)
    v = view(ad, "b")
    folder = v.testref_path(seed).parent
    halves = folder / f"halves_seed{seed}.json"
    new = {"half_seed": HALF_SEED, "n_test": len(ids), "a": ids[a].tolist(), "b": ids[b].tolist()}
    if halves.exists():
        if json.loads(halves.read_text()) != new:
            raise RuntimeError(f"{halves}: other halves than halve_test gives today")
        print(f"  {ad.model} seed {seed}: {folder} exists, its halves as today's", flush=True)
        return
    folder.mkdir(exist_ok=True)
    restrict(ad.testref_path(seed), v.testref_path(seed), b, len(ids))
    restrict(ad.draws_path(seed), v.draws_path(seed), b, len(ids))
    v.curve_path(seed).write_text(json.dumps({"schema": names.SCHEMA, "model": ad.model, "seed": seed,
        "rows": f"test half B ({len(b)} rows)", "curve": {}, "mc_reference": {}}, indent=1))
    halves.write_text(json.dumps(new))
    print(f"  {ad.model} seed {seed}: half B ({len(b)} of {len(ids)} test rows) -> {folder}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = p.parse_args()
    for model in args.models:
        for seed in args.seeds:
            write(adapters.get(model), seed)
