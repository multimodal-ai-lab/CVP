"""The one report format of every model's results (schema `SCHEMA`).

One json per (model, seed) at `report_path(model, seed)`; `write` lists its keys.
A row holds the fidelity metrics (distance to MC), the label metrics (acc and vqa_score as fractions), the default
metric set (`UNCERTAINTY`, `DETECTION`; a stored row may lack it) and the cost (`REQUIRED`). A point method (MAP, MAP +
T, MAP + VS) has mi_* = None.

- `load` reads every stored schema under the current names of cvp.evaluation.names; `write_run` and `write`
    refuse an old name, and a row fitted on test half A (`_on-testa`) outside a half-B report (`HALF_B`).
- `frame`, `seed_stats` and `per_seed` turn reports into pandas tables; `examples` does it for the predictions files.
- The live report (name "report") reads its MC-m curve from the independent curve file of capture --steps curve
    when one exists (`with_indep_curve`); the frozen `report_frozen` keeps its stored curve.

Pure python: the LLM venvs (Python 3.10) import it too. Usage: `df = frame(models=["cifar10_resnet20_ivon"])`.
"""
import json
import os
from pathlib import Path

from cvp.evaluation import names
from cvp.model_table import MODELS

SCHEMA = names.SCHEMA
HALF_B = "halfb"   # the view of test half B (cvp.pipeline.views.half): its reports alone may hold _on-testa rows
HEADS = ("softmax", "sigmoid", "choice")   # K-way softmax / per-answer sigmoid (VQAv2) / multiple choice (LLMs)
PAPER_METHODS = ("map", "map_T", "map_VS", "cvp", "cvp_k1", "streamlining", "streamlining_k1", "bdk", "ledd", "pend2")
NOT_APPLICABLE = {   # head -> {paper method: why the method has no row there}; tables print "n/a", the audit skips them
    "sigmoid": {"pend2": "Proxy-EnD² distills into one Dirichlet over a simplex; the VQAv2 head has 3,129 independent "
        "sigmoids (not applicable, no Beta variant)"},
}
POINT_METHODS = ("map", "map_T", "map_VS", "bdk")   # no spread: mi_* are None (the BDK student is a deterministic net)
FIDELITY = ("kl_to_mc", "conf_absdiff", "entropy_absdiff", "entropy_pearson", "mi_absdiff", "mi_pearson", "mi_spearman",
    "ed_h", "ed_e")
RISKS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)   # the C@R risk levels every row reports (0.1 % to
#       30 %; the paper shows 0.5 / 1 / 2 %)
LABEL = ("nll", "acc", "aurc", "ece", "ace", "brier", *(f"C@{r}" for r in RISKS))
LABEL_SIGMOID = ("bce", "vqa_score") + LABEL[2:]   # VQAv2: BCE and the soft VQA score in place of NLL and accuracy
UNCERTAINTY = ("entropy_mean", "mi_mean", "aleatoric_mean", "conf_mean")   # the default metric set (fidelity.
DETECTION = ("entropy_auroc_err", "mi_auroc_err")                          # uncertainty); DETECTION needs labels
SPREAD = ("aleatoric_mean",)   # beside the mi_* keys: None on a point method (no MI)
UNDEFINED_OK = DETECTION       # None when every test example is right or every one is wrong
REQUIRED = FIDELITY + LABEL + UNCERTAINTY + DETECTION + ("flops_rel",)


def required(head: str, labelled: bool = True, new: bool = False) -> tuple:
    """The metrics every paper method of a report with this head must carry; an unlabelled report (an OOD view) carries
    no label metric. new: a row written now, which also carries the default metric set (UNCERTAINTY, and DETECTION when
    labelled); a stored row may lack it."""
    default = (UNCERTAINTY + DETECTION * labelled) * new
    return FIDELITY + ((LABEL_SIGMOID if head == "sigmoid" else LABEL) if labelled else ()) + default + ("flops_rel",)


def none_ok(key: str, method: str, row: dict) -> bool:
    """A metric that may be None: an mi_* or SPREAD key on a point method, an UNDEFINED_OK key on any method, a key the
    row declares a hole (row["holes"]["keys"]: an input its scorer cannot have, with the reason)."""
    return key in UNDEFINED_OK or ((key.startswith("mi_") or key in SPREAD) and is_point(method, row)) or \
        key in row.get("holes", {}).get("keys", ())

REPO = Path(__file__).resolve().parents[3]
# The report variant every reader takes (load, seeds): "report" (today's) or "report_frozen" (frozen copies),
# set with the env CVP_REPORT. Writers keep their explicit name ("report" by default) and never follow the variant.
VARIANT = os.environ.get("CVP_REPORT", "report")

# model id -> its report directory (relative to the repo), from the model table (cvp.model_table)
REPORT_DIRS = {m: row.report_dir for m, row in MODELS.items()}
INDEP_CURVE = "test_ref_seed{seed}_mc{mc}_curve_indep.json"   # capture --steps curve: an independent MC-m curve
#       against the stored test reference (a ported model's), beside the report; its npz holds the block scalars


def indep_curves(model: str, seed: int) -> list[Path]:
    """The independent curve files of capture --steps curve for (model, seed) in the model's report directory."""
    return sorted((REPO / REPORT_DIRS[model]).glob(INDEP_CURVE.format(seed=seed, mc="*")))


def with_indep_curve(report: dict, model: str, seed: int) -> dict:
    """The report with mc_curve from its independent curve file (indep_curves; each row with flops_rel = m, as the
    score step adds it) when one exists; the stored curve moves to mc_curve_stored and the file name to
    mc_curve_source. write restores the stored curve, so the overlay never reaches a report file. Raises on two
    files, or on a curve against a reference of other draws than the report's."""
    paths = indep_curves(model, seed)
    if not paths:
        return report
    if len(paths) > 1:
        raise RuntimeError(f"{model} seed {seed}: independent curves {[p.name for p in paths]}")
    c = names.curve(json.loads(paths[0].read_text()))
    if report.get("ref_draws") not in (None, c["ref_draws"]):   # a ported report may not record its draws
        raise RuntimeError(f"{paths[0].name}: a curve against MC-{c['ref_draws']}, the report's MC-{report['ref_draws']}")
    return report | {"mc_curve": {m: row | {"flops_rel": float(m)} for m, row in c["curve"].items()},
        "mc_curve_stored": report["mc_curve"], "mc_curve_source": paths[0].name}


def _found(new: Path, old: list) -> Path:
    """new if it exists, else the one of old that exists, else new (a report stored under its old name)."""
    if new.exists():
        return new
    found = [p for p in old if p.exists()]
    return found[0] if found else new


def report_path(model: str, seed: int, name: str = "report") -> Path:
    """<REPORT_DIRS[model]>/<name>_seed<seed>.json, or the file under an old name of `name` (names.old_report_names)
    when only that one exists; name "report" is THE report the tables read, another name a report of its own beside
    it (cvp.pipeline.run's verification rescore). write always writes the name itself."""
    d = REPO / REPORT_DIRS[model]
    return _found(d / f"{name}_seed{seed}.json", [d / f"{o}_seed{seed}.json" for o in names.old_report_names(name)])


def is_point(method: str, row: dict) -> bool:
    """A point-mass method (no spread, mi_* None): a POINT_METHODS key, or a row flagged "point": True by its scorer."""
    return method in POINT_METHODS or row.get("point") is True


def predictions_path(model: str, seed: int, name: str = "report") -> Path:
    """Beside the report: every method's per-example record (fidelity.per_example), one npz per (model, seed); see
    write_predictions. A report of another name (report_path) has its own <name>_predictions_seed<seed>.npz."""
    d = REPO / REPORT_DIRS[model]
    return _found(d / _predictions_file(name, seed),
        [d / _predictions_file(o, seed) for o in names.old_report_names(name)])


def _predictions_file(name: str, seed: int) -> str:
    return f"{'predictions' if name == 'report' else f'{name}_predictions'}_seed{seed}.npz"


def write_predictions(model: str, seed: int, ids, labels, records: dict, name: str = "report",
        label_scores=None, provenance: dict | None = None) -> Path:
    """One npz of per-example records: "ids" = the dataset's own id of every input, in row order
    (the test split's image index, the VQA question_id, the LLM example id), so rows can be matched with labels,
    images and other runs later; "labels" = the class index, or for the sigmoid head (VQAv2) the sparse soft labels:
    labels = answer indices [N, 10] and label_scores = their VQA scores [N, 10] (pad -1; cvp.evaluation.heads
    sparse_labels / dense_labels); records = {method or "reference": {field: [N] array}} -> keys "<method>/<field>";
    provenance, when given, under "provenance" as a JSON string (sorted keys).
    Raises on duplicate ids, a record of another length, or label_scores of another shape than labels."""
    import numpy as np
    ids, labels = np.asarray(ids), np.asarray(labels)
    if len(np.unique(ids)) != len(ids) or labels.shape[0] != len(ids):
        raise ValueError(f"{model} seed {seed}: {len(ids)} ids ({len(np.unique(ids))} unique), "
            f"{labels.shape[0]} labels")
    if "reference" not in records:
        raise KeyError(f"{model} seed {seed}: no reference record")
    half_b_only(model, seed, records, name)
    flat = {"ids": ids, "labels": labels}
    if label_scores is not None:
        flat["label_scores"] = np.asarray(label_scores)
        if flat["label_scores"].shape != labels.shape:
            raise ValueError(f"{model} seed {seed}: label_scores {flat['label_scores'].shape}, labels {labels.shape}")
    for method, rec in records.items():
        for field, v in rec.items():
            if len(v) != len(ids):
                raise ValueError(f"{model} seed {seed}: {method}/{field} has {len(v)} rows, ids {len(ids)}")
            flat[f"{method}/{field}"] = np.asarray(v)
    if provenance is not None:
        flat["provenance"] = np.asarray(json.dumps(provenance, sort_keys=True))
    path =REPO / REPORT_DIRS[model] / _predictions_file(name, seed)
    np.savez(path, **flat)
    return path


def check_row(row: dict, method: str, keys=REQUIRED) -> None:
    """Raise on a missing metric, or on a None one that none_ok does not allow."""
    missing = [k for k in keys if k not in row or (row[k] is None and not none_ok(k, method, row))]
    if missing:
        raise KeyError(f"method {method}: missing {missing}")


def holes(report: dict, keys=None) -> dict:
    """{paper method: [missing metric]} of one report (keys: required(head) by default), for the audit (no raise)."""
    keys = required(report["head"], report.get("labelled", True)) if keys is None else keys
    out = {}
    for name, key in report.get("paper_methods", {}).items():
        row = report["methods"].get(key, {})
        miss = [k for k in keys if k not in row or (row[k] is None and not none_ok(k, name, row))]
        if miss:
            out[name] = miss
    return out


def load(model: str, seed: int, name: str | None = None) -> dict:
    """One report under the new names (names.report), whatever schema its file has; the live report "report" with
    the independent MC-m curve where one exists (with_indep_curve)."""
    name = VARIANT if name is None else name
    path = report_path(model, seed, name)
    try:
        report = names.report(json.loads(path.read_text()))
    except (KeyError, ValueError) as e:
        raise type(e)(f"{path}: {e}") from None
    return with_indep_curve(report, model, seed) if name == "report" else report


def paper_row(report: dict, name: str) -> dict:
    """The row the paper reports for method `name` (a PAPER_METHODS entry); KeyError if this report has none."""
    if name not in PAPER_METHODS:
        raise KeyError(f"{name} is not a paper method ({PAPER_METHODS})")
    return report["methods"][report["paper_methods"][name]]


def _seeds(model: str, name: str) -> list[int]:
    """The seeds with a report `name` under that name or an old name of it."""
    d = REPO / REPORT_DIRS[model]
    return sorted({int(f.stem.rsplit("seed", 1)[1]) for n in (name, *names.old_report_names(name))
        for f in d.glob(f"{n}_seed[0-9]*.json")})


def seeds(model: str, name: str | None = None) -> list[int]:
    """The seeds with a report `name` (None: VARIANT) of the model."""
    return _seeds(model, VARIANT if name is None else name)


def _rows(report: dict, paper) -> list:
    """(method, key, budget, row) of one report for frame(): the methods (paper=False: every key; True: the paper
    methods under their PAPER_METHODS names; "budget": the paper_budget rows), then "mc_reference" and "MC-<m>" (the
    curve, with its MC-vs-MC energy distance ed_h_v as ed_h)."""
    if paper == "budget":
        out = [(a, k, int(n), report["methods"][k]) for a, by_n in report.get("paper_budget", {}).items()
            for n, k in by_n.items()]
    elif paper:
        out = [(a, k, None, report["methods"][k]) for a, k in report["paper_methods"].items()]
    else:
        out = [(k, k, None, row) for k, row in report["methods"].items()]
    out.append(("mc_reference", "mc_reference", None, report["mc_reference"]))
    ed = (report.get("ed_floor") or {}).get("curve", {})
    for m, row in report["mc_curve"].items():
        if m in ed:
            if "ed_h" in row:
                raise ValueError(f"{report['model']} seed {report['seed']}: MC-{m} holds ed_h and ed_h_v")
            row = dict(row, ed_h=ed[m]["ed_h_v"])
        out.append((f"MC-{m}", f"MC-{m}", None, row))
    return out


def frame(models=None, seeds=None, name: str | None = None, methods=None, metrics=None, paper=False, percent=False):
    """Every numeric metric of the reports as one long pandas DataFrame, one line per
    (model, seed, method, metric): columns model, seed, method, metric, value (float), head; with paper=True also key
    (the stored method key behind the paper name), with paper="budget" key and budget (the budget row's N).

    models: REPORT_DIRS ids (None: all); seeds: None = each model's seeds of `name`; name: the report name (None:
    VARIANT, i.e. "report" or the frozen "report_frozen"; an experiment's own report, e.g. "rules"). method: the
    report key (paper=False), the PAPER_METHODS name (paper=True / "budget"); every frame also holds "mc_reference" and
    "MC-<m>". methods / metrics narrow the frame; one of them that matches nothing raises. Strings, bools, lists and
    None (a point method's mi_*) are left out: a missing line is a missing value. percent: the fractions of
    names.PERCENT (acc, vqa_score) times 100, for display. pandas is imported here (the LLM venvs have none)."""
    import pandas as pd
    name = VARIANT if name is None else name
    paper_cols = {"budget": ["key", "budget"], True: ["key"], False: []}[paper]
    lines = []
    for model in REPORT_DIRS if models is None else models:
        for seed in _seeds(model, name) if seeds is None else seeds:
            report = load(model, seed, name)
            for method, key, budget, row in _rows(report, paper):
                if methods is not None and method not in methods:
                    continue
                extra = {"budget": (key, budget), True: (key,), False: ()}[paper]
                lines += [(model, seed, method, metric, float(v) * (100 if percent and metric in names.PERCENT else 1),
                    report["head"], *extra) for metric, v in row.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    and (metrics is None or metric in metrics)]
    df = pd.DataFrame(lines, columns=["model", "seed", "method", "metric", "value", "head", *paper_cols])
    for col, want in (("method", methods), ("metric", metrics)):
        absent = sorted(set(want or ()) - set(df[col]))
        if absent:
            raise KeyError(f"frame({name}): no {col} {absent} in models {models}, seeds {seeds}")
    return df


def examples(models=None, seeds=None, methods=None, fields=None, name: str = "report"):
    """The per-example records of the predictions files (write_predictions) as one long pandas DataFrame, one line per
    (model, seed, method, id, field): columns model, seed, method, id (the dataset's own id), field, value (float).

    method: the record's current name (names.record), "reference" for the MC reference. name: the report whose
    predictions file is read (predictions_path; the frozen variant has none). seeds None: each model's seeds with that
    file. methods / fields narrow the table; one of them that matches nothing raises, as does a missing file."""
    import numpy as np
    import pandas as pd
    parts = []
    for model in REPORT_DIRS if models is None else models:
        d = REPO / REPORT_DIRS[model]
        found = sorted({int(f.stem.rsplit("seed", 1)[1]) for n in (name, *names.old_report_names(name))
            for f in d.glob(_predictions_file(n, "[0-9]*"))})
        for seed in found if seeds is None else seeds:
            with np.load(predictions_path(model, seed, name)) as z:
                for key in z.files:
                    prefix, sep, field = key.partition("/")
                    method = names.record(prefix) if sep else None
                    if sep and (methods is None or method in methods) and (fields is None or field in fields):
                        parts.append(pd.DataFrame({"model": model, "seed": seed, "method": method, "id": z["ids"],
                            "field": field, "value": z[key].astype(np.float64)}))
    cols = ["model", "seed", "method", "id", "field", "value"]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    for col, want in (("method", methods), ("field", fields)):
        absent = sorted(set(want or ()) - set(df[col]))
        if absent:
            raise KeyError(f"examples({name}): no {col} {absent} in models {models}, seeds {seeds}")
    return df


def per_seed(df, seeds):
    """A frame() of one model per seed: index `seeds`, one column per (method, metric[, budget]), e.g. ["cvp",
    "kl_to_mc"]. Raises when a column is held by some seeds only (several models: duplicate entries); narrow the frame
    first."""
    cols = [c for c in df.columns if c not in ("model", "seed", "value", "key", "head")]
    df = df[df.seed.isin(seeds)]
    n = df.groupby(cols).size()
    if (n < len(seeds)).any():
        raise KeyError(f"per_seed: not on every seed of {list(seeds)}: {n[n < len(seeds)].to_dict()}")
    return df.pivot(index="seed", columns=cols, values="value").reindex(list(seeds))


def seed_stats(df):
    """Seed mean, SEM (ddof 1; NaN for one seed) and n of a frame() per group of every column but seed, value and key,
    in numpy arithmetic (bit for bit the tables' per-seed means; pandas' own differ in the last bit)."""
    import numpy as np
    by = [c for c in df.columns if c not in ("seed", "value", "key")]
    sem = lambda v: np.std(v.to_numpy(), ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    mean = lambda v: np.mean(v.to_numpy())   # np.mean itself would be mapped to pandas' own mean
    return df.groupby(by, sort=False)["value"].agg(mean=mean, sem=sem, n="count").reset_index()


def half_b_only(model: str, seed: int, keys, name: str) -> None:
    """Raise when method keys fitted on test half A (_on-testa) go into a report (or predictions file) `name` that is
    not of the view of half B (HALF_B, <name>_HALF_B): half A never enters a score, nor a report the paper reads."""
    testa = [k for k in keys if "_on-testa" in k]
    if testa and name != HALF_B and not name.endswith(f"_{HALF_B}"):
        raise ValueError(f"{model} seed {seed}: rows fitted on test half A {testa} go only into a report of the view "
            f"of half B (<name>_{HALF_B}), not into {name!r}")


def write(model: str, seed: int, report: dict, name: str = "report") -> Path:
    """Write one report and return its path; `write` sets the schema, the model and the seed.

    Raises ValueError for an old report name or an unknown head, and KeyError for a paper method without a row.
    No key may be an old name (names.refuse). The keys of a report:

        "head":         one of HEADS              "ref_draws":   MC draws of the reference
        "n_test":       test inputs scored        "methods":     {method key: row}, every scored method
        "paper_methods": {PAPER_METHODS name: method key}, the row the paper reports for each method
        "paper_budget": {method: {N: method key}}, the budget rows of the paper methods
        "mc_reference": the label metrics of the MC reference itself
        "mc_curve":     {m: row}, independent MC-m against the reference (block protocol)
        "ed_floor":     the MC-vs-MC energy distance; "mi_spearman_floor": what the MC-vs-MC MI Spearman uses
        "flops", "legacy_methods" (old-format rows that no paper method names), "provenance" (a ported report's
        sources)
        "labelled":     False on an unlabelled report (an OOD view); absent means True

    The paper methods of a model with FLOP bench cells (results/bench/flops) also carry flops_rel_full, the full op
    count over MAP's, beside flops_rel (a matmul-only count on the from-scratch models).
    """
    report = {"schema": SCHEMA, "model": model, "seed": seed, **report}
    if "mc_curve_stored" in report:   # a loaded live report: its file keeps the stored curve (with_indep_curve)
        report = {k: v for k, v in report.items() if k not in ("mc_curve_stored", "mc_curve_source")} | {
            "mc_curve": report["mc_curve_stored"]}
    names.refuse(report)
    if names.report_name(name) != name:
        raise ValueError(f"{model} seed {seed}: report name {name!r} is an old name: {names.report_name(name)!r}")
    if report.get("head") not in HEADS:
        raise ValueError(f"{model}: head {report.get('head')!r} not in {HEADS}")
    bad = {n: k for n, k in report.get("paper_methods", {}).items() if n not in PAPER_METHODS or k not in report["methods"]}
    if bad:
        raise KeyError(f"{model} seed {seed}: paper_methods without a row or unknown name: {bad}")
    half_b_only(model, seed, report["methods"], name)
    path = REPO / REPORT_DIRS[model] / f"{name}_seed{seed}.json"
    path.write_text(json.dumps(report, indent=1))
    return path


def write_run(model: str, seed: int, report: dict, name: str = "report") -> Path:
    """write() for a NEW run (every scorer: every run produces every metric, cvp.pipeline.score.Scoring.metrics): each
    method row must carry every key of required(head, labelled, new=True), None only where none_ok allows it
    (check_row), and the report its MC reference and MC curve (an unlabelled report: may be {}; the OOD view draws no
    curve) and MC-vs-MC energy distance. Only a ported report goes through write() instead."""
    head, labelled = report.get("head"), report.get("labelled", True)
    if head not in HEADS:
        raise ValueError(f"{model}: head {head!r} not in {HEADS}")
    for method, row in report["methods"].items():
        check_row(row, method, required(head, labelled, new=True))
    absent = [k for k in ("mc_reference", "mc_curve") * labelled + ("ed_floor",) if not report.get(k)]
    if absent:
        raise KeyError(f"{model} seed {seed}: report without {absent}")
    return write(model, seed, report, name)
