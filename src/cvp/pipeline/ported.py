"""The code that exists only for the stored, ported files of the submission; a new model never touches it.

adopt copies today's paper-row fits under the methods' fit-file names (the driver's --adopt): an adapter's own
adopt_fit, else the fit file or the MAP + T row of the ported report (adopt_source).
"""
import torch

from cvp.evaluation import reports
from cvp.pipeline import cli, methods as M, provenance as PV
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.methods import base as B
from cvp.pipeline.methods.twin import LR


def adopt_source(ad: ModelAdapter, seed: int, method) -> tuple[dict | None, str]:
    """(The fit object to save, where it came from) of a paper row of the ported report."""
    rep = reports.load(ad.model, seed)
    key = rep["paper_methods"].get(method.name)
    if key is None:
        return None, "the ported report has no paper row"
    row = rep["methods"][key]
    if method.name == "map_T":
        if "grid_T" not in row and "fit_ce" not in row:
            return None, f"row {key} is neither a grid nor an L-BFGS MAP + T fit"
        protocol = "grid" if "grid_T" in row else "lbfgs"
        return {"T": row["T"], "protocol": protocol, **{k: v for k, v in row.items() if k in
            ("fit_kl", "fit_kl_T1", "holdout_kl", "holdout_kl_T1", "n_fit", "n_holdout", "grid_T", "teacher",
            "fit_ce", "fit_holdout", "fit_on", "pool_logit_sum", "pool_logit_abs_sum")}}, f"report row {key}"
    src = ad.dir() / (row.get("fit_file") or f"fit_{row.get('alias_of', key)}_seed{seed}.pt")
    if not src.exists():
        return None, f"row {key}: no fit file {src.name}"
    fit = torch.load(src, weights_only=False)
    cap, rec = method.cap(ad), fit["grid"][fit["lr"]]
    bad = {k: v for k, v in (("lr", fit["lr"]), ("row fit_lr", row.get("fit_lr")), ("cap", rec["max_epochs"]),
        ("fit_n", fit.get("fit_n"))) if v != {"lr": LR, "row fit_lr": LR, "cap": cap, "fit_n": ad.fit_n}[k]}
    if bad:
        return None, f"{src.name} is another protocol: {bad}"
    return fit | {"adopted_from": src.name}, src.name


def adopt(ad: ModelAdapter, seed: int, names) -> None:
    """Each method's fit under its fit_name: ad.adopt_fit, else a paper row's (adopt_source); once more where the
    adopted fit makes the name another (the cap rule's refit, twin.py)."""
    for method in M.resolve(names, ad):
        done = set()
        while (stem := method.fit_name(ad, seed)) not in done:
            done.add(stem)
            dest = B.fit_path(ad, seed, stem)
            if dest.exists():
                continue
            own = ad.adopt_fit(seed, stem)
            got, how = own if own is not None else adopt_source(ad, seed, method)
            if got is None:
                print(f"  {ad.model} seed {seed} {method.name}: not adopted ({how})", flush=True)
                break
            cli.save_pt(dest, got | {"provenance": PV.record("run.adopt", {"seed": seed}, protocol={"source": how})
                | {"source": PV.current(got.get("provenance"))}})
            print(f"  {ad.model} seed {seed} {method.name}: {how} -> {dest.name}", flush=True)
