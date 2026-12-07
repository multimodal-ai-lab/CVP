"""Views: one model's adapter, fits and methods, scored against another MC reference.

A view is a shallow copy of the model's adapter (derive) with `view` set to a View and its test set and capture paths
replaced. The driver applies it (cvp.pipeline.run --view <kind>:<arg>); capture's test step runs on it; the score
step writes the view's reports, named by report_name. KINDS maps a kind to the module whose view(ad, arg) builds
the copy (views/ood.py, views/alpha.py, views/ref.py, views/half.py). ood_detection gives the OOD-detection AUROC from the stored
predictions files of the model and of an OOD view (CPU).
"""
import copy
import importlib
from dataclasses import dataclass

KINDS = {"ood": "cvp.pipeline.views.ood", "alpha": "cvp.pipeline.views.alpha", "ref": "cvp.pipeline.views.ref",
    "half": "cvp.pipeline.views.half"}


@dataclass(frozen=True)
class View:
    name: str
    labelled: bool
    ref_stream: int
    curve: tuple[tuple[int, ...], int] | None = None


def apply(ad, spec: str):
    """The adapter copy of view `spec` ("<kind>:<arg>", e.g. "ood:svhn")."""
    kind, _, arg = spec.partition(":")
    if kind not in KINDS:
        raise ValueError(f"view {spec!r}: kind {kind!r} not in {sorted(KINDS)}")
    return importlib.import_module(KINDS[kind]).view(ad, arg)


def derive(ad, view: View, **methods):
    """A shallow copy of ad with `view` set and `methods` (name -> callable) replacing its own; the capture paths
    (test reference, curve, reference draws) move into <ad.dir()>/<view.name>/."""
    out = copy.copy(ad)
    out.view = view
    for role in ("testref_path", "curve_path", "draws_path"):
        own = getattr(ad, role)
        setattr(out, role, lambda seed, own=own: own(seed).parent / view.name / own(seed).name)
    for name, fn in methods.items():
        setattr(out, name, fn)
    return out


def labelled(ad) -> bool:
    return ad.view is None or ad.view.labelled


def report_name(ad, name: str) -> str:
    """The report `name` of an adapter or view: "report" is a view's own report (<view.name>), any other name gets
    the view's name appended (rescore -> rescore_<view.name>)."""
    if ad.view is None:
        return name
    return ad.view.name if name == "report" else f"{name}_{ad.view.name}"


def ood_detection(model: str, seed: int, view: str, name: str = "report", methods=None) -> dict:
    """{method: fidelity.ood_auroc} on CPU from two predictions files of report `name`: the model's own (the ID test
    set) and the view's (e.g. view "ood_svhn": its report ood_svhn, or rescore_ood_svhn for name "rescore"). methods
    None: every method both files hold (the MC reference as "reference"); a named method that one of them lacks
    raises."""
    import numpy as np

    from cvp.evaluation import fidelity, names, reports

    def records(report: str) -> dict:
        with np.load(reports.predictions_path(model, seed, report)) as z:
            out = {}
            for k in z.files:
                prefix, sep, field = k.partition("/")
                if sep and field in ("entropy", "mi"):
                    out.setdefault(names.record(prefix), {})[field] = z[k]
            return out
    ind, ood = records(name), records(view if name == "report" else f"{name}_{view}")
    both = [a for a in ind if a in ood] if methods is None else list(methods)
    absent = [a for a in both if a not in ind or a not in ood]
    if absent:
        raise KeyError(f"{model} seed {seed}: no record of {absent} in the ID or the {view} predictions file")
    return {a: fidelity.ood_auroc(ind[a], ood[a]) for a in both}
