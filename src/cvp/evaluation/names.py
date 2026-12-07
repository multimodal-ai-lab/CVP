"""The translation table: every old name of a stored file mapped to its current name.

Stored files keep the names they were written with. Readers translate them with this table, and writers refuse an
old name. This module is the one place that lists old names.

- `report(r)` / `curve(c)` / `fields(d)`: a report, a capture's curve json or a row under the current names;
    `result(d)`: a stored result json outside the report format.
- `refuse(r)`: raise when a report to write holds an old name.
- `methods(rows)` / `top(d)`: a stored {method key: value} table or a stored json's top-level keys under the new
    names.
- `model(m)`, `method(key)`, `old_stems(s)`, `record(prefix)`, `report_name(n)`, `map_call(n)`, `PLACEMENT`: single
    names.
- `uci_result(d)` / `uci_methods(rows)` / `uci_predictions(arrays)` / `uci_method(key)`: the UCI study's stored files
    and method keys (table `UCI`).

Pure Python: the LLM venvs (Python 3.10) import it. Usage: `names.report(json.loads(path.read_text()))`.
"""
import re

OLD_SCHEMA = "cvp-report/1"
SCHEMA_2 = "cvp-report/2"   # the current names, the rows under the old keys of TOP_ROWS
SCHEMA = "cvp-report/3"

# ── model ids ────────────────────────────────────────────────────────────────
MODELS = {   # old model id -> <dataset>_<arch>[_<scope>]_<posterior> (cvp.model_table)
    **{m: f"{m}_ivon" for m in ("cifar10_resnet20", "cifar10_preresnet110", "cifar10_resnet18wide",
        "cifar10_densenet121", "cifar100_resnet20", "cifar100_preresnet110", "cifar100_resnet18wide",
        "cifar100_densenet121", "tinyimagenet_resnet20", "tinyimagenet_preresnet110", "tinyimagenet_resnet18wide",
        "tinyimagenet_densenet121", "cifar100_vitti4", "cifar100_vits4", "dtd_vitb16", "resisc45_vitb16",
        "isic2019_vitb16", "eyepacs_vitb16", "dtd_vitb16_last2", "resisc45_vitb16_last2", "isic2019_resnet18",
        "imagenet_resnet50", "cifar10_vitsubtiny", "cifar100_vitb16", "nlvr2_beit3", "vqav2_vilt", "vqav2_beit3")},
    "obqa_ivonlora": "obqa_llama2_lora_ivon", "arc_c_ivonlora": "arcc_llama2_lora_ivon",
    "obqa_blob": "obqa_llama2_lora_blob", "arc_c_blob": "arcc_llama2_lora_blob",
}


def model(m: str) -> str:
    """The new id of a stored model id (a new id maps to itself)."""
    return MODELS.get(m, m)


def old_models(m: str) -> list[str]:
    """The old ids a stored folder of this new model id may carry."""
    return [o for o, n in MODELS.items() if n == m]


# ── top-level report keys ────────────────────────────────────────────────────
TOP = {"mc_s": "ref_draws", "ed_test_mc_halves": "ed_floor", "mi_spearman_reference": "mi_spearman_floor",
    "paper_sizes": "paper_budget"}   # OLD_SCHEMA
TOP_ROWS = {"arms": "methods", "paper_arms": "paper_methods", "legacy_arms": "legacy_methods"}   # OLD_SCHEMA, SCHEMA_2
RESULT = {**TOP_ROWS, "arm": "method"}   # a stored result json outside the report format (a labelled result
#   file, a UCI runs_metrics.json, rule_validation/output.json) and its records: {method: row} under "methods"
UCI_PREDICTIONS = "arms.npz"   # the UCI tree's per-method test predictions: a stored file name its writers keep,
#   since fullcov_uci.py merges into the existing files (its key list: RESULT, its method names: UCI)
TOP_KEYS = ("schema", "model", "seed", "head", "labelled", "ref_draws", "n_test", "methods", "paper_methods",
    "paper_budget", "mc_reference", "mc_curve", "ed_floor", "mi_spearman_floor", "flops", "cost", "legacy_methods",
    "holes", "map_check_relaxed", "provenance")

# ── method keys ──────────────────────────────────────────────────────────────
# A method key: <stem>[_n<N>][<tag>][_val][_obj-<objective>][_on-<fit data>][_stop-<rule>]; the stem a paper method,
# a student or <rules>_<placement>; <cvp|streamlining>_<T|VS>[joint|adam]: the method plus a logit temperature or
# vector scaling, fitted after its own fit (L-BFGS; adam: Adam on cached moments) or jointly (cvp.pipeline.methods). A
# stored protocol tag stays in its key (two stored keys of one report differ by their tags alone). The last three are
# the fit settings of cvp.pipeline.methods (new names only).
STUDENTS = {"lora": "bdk", "dirof": "pend2"}
PAPER = {"cvp_t1": "cvp_k1", "streamlining_t1": "streamlining_k1", "streamlining_T1": "streamlining_k1"}
SUFFIX = {"t1": "k1", "pos": "prenl", "chan": "prenl_chan", "pos_add": "prenl_offset", "pos_affine": "prenl_affine",
    "pos_affstd": "prenl_affstd", "layer_add": "layer_offset", "all": "base"}
SUFFIXES = ("k1", "logit", "prenl", "prenl_chan", "block", "base", "layer", "layer_noattn", "all_sites", "prenl_offset",
    "prenl_affine", "prenl_affstd", "layer_offset", "layer_affine", "layer_affstd", "all_sites_tied",
    "layer_noattn_offset", "layer_noattn_affine", "layer_noattn_affstd")
MAP_SETS = ("cvp", "sl", "act", "norm", "out", "noact", "nonorm", "noout", "attdet", "attdelta", "attprobit",
    "attprobitd", "attqlin", "attvo", "attpv")
ATTN = {"delta": "attdelta", "deterministic": "attdet", "query_lin": "attqlin", "score_probit": "attprobit",
    "score_probit_delta": "attprobitd", "value_only": "attvo"}   # attn_<strategy>_layer[_s]_lr0.01 -> <rule set>_...
# a hybrid plan's key (cvp.pipeline.methods.hybrid; ledd2mc: methods.ledd_points), then its budget _n<N> and its fit
# settings (fit)
HYBRID = re.compile(r"h_(?P<study>mc2cvp|map2cvp|cvp2mc|cvp2map|cvp2maps|sl2mc|map2mc|map2cvp2mc|ledd2mc)"
    r"_at(?P<site>\d+)"
    r"(_to(?P<to>\d+))?(_S(?P<s>\d+))?(_(?P<noise>[abc])(?P<set>\d*))?(?P<frozen>_frozen)?"
    r"(_elr(?P<elr>\d+(\.\d+)?))?(_acc(?P<acc>\d+))?(_n(?P<n>\d+))?(?P<paper>_paper)?"
    r"(?P<fit>(_obj-[a-z0-9]+)?(_on-[a-z0-9]+)?(_stop-[a-z]+)?)")
KEPT = re.compile(   # stored keys outside the grammar, kept as they are: the LLM driver's keys, retired studies,
    #                  the VQA / ResNet-50 paper CVP keys, map_t (it shares reports with map_T)
    r"cvp_(q_var|v_only)_.*|cvp_pos_(ed|edsel|logit2_ed|qlin|qlin_kq)|cvp_t1_qlin|cvp_chan_(ed|edsel)|cvp_logit_ed"
    r"|ledd_(ed|det|det_val)|cvp_layer_(shift|sigs)(_n\d+)?(_lr0\.01)?|last_layer(_T)?|mc256_weight_space|sl_val"
    r"|map_t(_val)?|att(delta|probit|probitd)_layers(_n\d+_lr0\.01)?|mc\d+(_T|_alpha)?")
_SUF = "|".join(sorted({*SUFFIX, *SUFFIXES}, key=len, reverse=True))
_KEY = re.compile(rf"(?P<stem>map|map_T|map_VS|(cvp|streamlining)(_(T|VS)(joint|adam)?)?|cvp_refit|ledd"
    rf"|{'|'.join(STUDENTS)}|{'|'.join(STUDENTS.values())}|(?P<rules>[a-z]+)_(?P<p>{_SUF}))(?P<n>_n\d+)?"
    r"(?P<tag>(_rr1113(c100|x2)?|(_s)?_lr0\.01(_cap100)?|_pf)?)"
    r"(?P<val>_val)?(?P<set>(_obj-[a-z0-9]+)?(_on-[a-z0-9]+)?(_stop-[a-z]+)?)")
FLOP_KEYS = {"cvp_t1": "cvp_k1", "streamlining_t1": "streamlining_k1", "sl_t1": "sl_k1", "lora": "bdk",
    "dirof": "pend2", "cvp_pos": "cvp_prenl", "cvp_chan": "cvp_prenl_chan"}   # flops.relative_to_map: methods, map sets


def method(key: str) -> str:
    """The new name of a stored method key (a new name maps to itself); KeyError for a key outside the table."""
    if key in PAPER:
        return PAPER[key]
    if KEPT.fullmatch(key) or HYBRID.fullmatch(key) or key in PAPER.values():
        return key
    if (m := re.fullmatch(r"attn_([a-z_]+?)_layer(_s)?_lr0\.01", key)) and m[1] in ATTN:
        return f"{ATTN[m[1]]}_layer{m[2] or ''}_lr0.01"
    m = _KEY.fullmatch(key)
    if m is None or (m["rules"] is not None and m["rules"] not in MAP_SETS):
        raise KeyError(f"method key {key!r}: not in the translation table (cvp.evaluation.names)")
    stem = STUDENTS.get(m["stem"], m["stem"]) if m["rules"] is None else f"{m['rules']}_{SUFFIX.get(m['p'], m['p'])}"
    return stem + (m["n"] or "") + m["tag"] + (m["val"] or "") + m["set"]


def methods(rows: dict) -> dict:
    """rows ({stored method key: value}) under the new method names; KeyError for a key outside the table or two keys
    with one new name."""
    return _rename(rows, {k: method(k) for k in rows}, "methods")


def record(prefix: str) -> str:
    """The new name of a per-example record prefix: "reference", a method key or <method>_b<g> (an MC-m block)."""
    if prefix == "reference":
        return prefix
    m = re.fullmatch(r"(.+)(_b\d+)", prefix)
    return method(m[1]) + m[2] if m else method(prefix)


def old_stems(stem: str) -> list[str]:
    """The old names a fit file of this new stem (fit_<stem>_seed<N>.pt) may carry on disk, each mapping to stem."""
    m = _KEY.fullmatch(stem)
    if m is None:
        return []
    head = m["stem"] if m["rules"] is None else m["rules"]
    rest = stem[len(m["stem"]):]
    if m["rules"] is None:
        heads = [o for o, n in {**STUDENTS, **PAPER}.items() if n == head]
    else:
        heads = [f"{m['rules']}_{o}" for o, n in SUFFIX.items() if n == m["p"]]
    return [h + rest for h in heads if method(h + rest) == stem]


PLACEMENT = {"position": "prenl", "channel": "prenl_chan", "offset": "prenl_offset", "affine": "prenl_affine",
    "affstd": "prenl_affstd", "layer": "all_sites", "all": "base"}


# ── moment-map call names ────────────────────────────────────────────────────
MAP_CALLS = {"_impl_gelu_exact": "gelu_exact", "_impl_delta_gelu": "gelu_delta",   # the twin fixtures'
    "_mvp_forward_impl": "_mf_forward_impl"}                                       # convert.map_calls names


def map_call(name: str) -> str:
    """The current name of a stored convert.map_calls implementation name."""
    return MAP_CALLS.get(name, name)


# ── report names ─────────────────────────────────────────────────────────────
REPORT_NAMES = {"pipeline": "rescore", "rules": "abl", "abl1k": "abl_n1000", "mc_t": "mc"}   # also <name>_<view>


def report_name(name: str) -> str:
    """The new name of a report name (<name>_seed<N>.json); a view's report <name>_<view> renames its stem."""
    stem, sep, view = name.partition("_ood_")
    return REPORT_NAMES.get(stem, stem) + sep + view if sep else REPORT_NAMES.get(name, name)


def old_report_names(name: str) -> list[str]:
    """The old names a report of this new name may carry on disk."""
    stem, sep, view = name.partition("_ood_")
    return [o + sep + view for o, n in REPORT_NAMES.items() if n == (stem if sep else name)]


# ── row fields and units ─────────────────────────────────────────────────────
FIELDS = {"entropy_corr": "entropy_pearson", "mi_corr": "mi_pearson",
    **{f"ed_test_{k}": f"ed_{k}" for k in ("h", "e", "kind", "draws", "ref_draws", "fit", "within", "ref", "features",
        "h_pred", "e_pred")},
    "fit_n": "n_fit", "fit_images": "n_fit", "holdout_n": "n_holdout", "n_hold": "n_holdout", "size": "budget"}
#   fit_n / fit_images / n_fit: the fit part of a row's pool (80 %); size / budget: the pool size N of a budget row
PERCENT = ("acc", "vqa_score")   # stored in percent under OLD_SCHEMA, as a fraction from SCHEMA_2 on
NESTED = ("blocks", "fidelity_blocks")   # row fields that hold a list of rows


def _rename(d: dict, table: dict, where: str) -> dict:
    """d with its keys renamed by table; raises when an old key and its new key are both present."""
    out = {}
    for k, v in d.items():
        new = table.get(k, k)
        if new in out:
            raise KeyError(f"{where}: {k!r} and another key both map to {new!r}")
        out[new] = v
    return out


def fields(d: dict) -> dict:
    """d with its old row field names renamed (a fit record's fields that become row fields)."""
    return _rename(d, FIELDS, "fields")


def top(d: dict) -> dict:
    """d with its old top-level report keys (TOP) renamed: a stored result json's or curve json's ref_draws, ed_floor,
    ..."""
    return _rename(d, TOP, "top-level keys")


def row(r: dict, old: bool) -> dict:
    """One report row under the new names; old: an OLD_SCHEMA row (old field names, percent values)."""
    out = _rename(r, FIELDS, "row") if old else dict(r)
    if old:
        out |= {k: out[k] / 100 for k in PERCENT if isinstance(out.get(k), (int, float))
            and not isinstance(out.get(k), bool)}
    for k in NESTED:
        if isinstance(out.get(k), list):
            out[k] = [row(b, old) if isinstance(b, dict) else b for b in out[k]]
    return out


def report(r: dict) -> dict:
    """A loaded report under the new names; raises on an unknown schema, an unknown top-level key or a collision."""
    schema = r.get("schema")
    if schema not in (OLD_SCHEMA, SCHEMA_2, SCHEMA):
        raise ValueError(f"schema {schema!r}, not {OLD_SCHEMA!r}, {SCHEMA_2!r} or {SCHEMA!r}")
    old = schema == OLD_SCHEMA
    where = f"{r.get('model')} seed {r.get('seed')}"
    out = _rename(r, TOP, where) if old else dict(r)
    if schema != SCHEMA:
        out = _rename(out, TOP_ROWS, where)
    unknown = sorted(set(out) - set(TOP_KEYS))
    if unknown:
        raise KeyError(f"{where}: unknown report keys {unknown}")
    out["schema"] = SCHEMA
    out["model"] = model(out["model"])
    out["methods"] = {k: row(v, old) for k, v in out["methods"].items()}
    if "legacy_methods" in out:
        out["legacy_methods"] = {k: row(v, old) for k, v in out["legacy_methods"].items()}
    out["mc_reference"] = row(out["mc_reference"], old)
    out["mc_curve"] = {m: row(v, old) for m, v in out["mc_curve"].items()}
    return _method_keys(out, where) if old else out


def _method_keys(out: dict, where: str) -> dict:
    """An OLD_SCHEMA report's method keys under the new names: the rows, the paper names, the budget rows, the holes,
    the FLOP table and the provenance's labels."""
    out["methods"] = _rename(out["methods"], {k: method(k) for k in out["methods"]}, f"{where} methods")
    out["paper_methods"] = {method(n): method(k) for n, k in out["paper_methods"].items()}
    if "paper_budget" in out:
        out["paper_budget"] = {method(n): {b: method(k) for b, k in by.items()}
            for n, by in out["paper_budget"].items()}
    if "holes" in out and not set(out["holes"]) <= {"keys", "why"}:   # {method: holes}, or one hole of the report
        out["holes"] = {method(k): v for k, v in out["holes"].items()}
    if isinstance(out.get("flops", {}).get("relative_to_map"), dict):
        out["flops"] = out["flops"] | {"relative_to_map": _rename(out["flops"]["relative_to_map"], FLOP_KEYS,
            f"{where} flops")}
    prov = out.get("provenance", {})
    if isinstance(prov, dict) and ("paper_labels" in prov or "size_labels" in prov):
        out["provenance"] = prov | {k: {method(a): v for a, v in prov[k].items()} for k in ("paper_labels",
            "size_labels") if k in prov}
    return out



def result(d: dict) -> dict:
    """A stored result json outside the report format (or one of its records) with its old keys renamed."""
    return _rename(d, RESULT, "result json")


# ── UCI method keys ──────────────────────────────────────────────────────────
# The UCI regression study (experiments/uci) names its methods by the method grammar above, with four parts of its
# own: the prefix la_<diag|full>_ (a Laplace posterior of the AdamW MAP net, diagonal or full), _fullcov (the full
# activation covariance), _h1 (a per-input variance head) and _alpha (one posterior temperature). _val: fitted on the
# labelled validation part; _obj-ed<lam>: fitted to KL + lam x energy distance; mc8000: the MC predictive of the
# 8000 teacher draws (every stored UCI file has mc_draws 8000); mc64: the mean over disjoint 64-draw blocks.
_UCI_LA = (("mc", "mc8000"), ("stream_t1", "streamlining_k1"), ("stream_val", "streamlining_val"),
    ("cvp_t1", "cvp_k1"), ("cvp_val", "cvp_logit_val"))
UCI = {   # stored UCI method key -> current name
    "map_val": "map_T_val", "mc1000": "mc8000", "mc_alpha": "mc8000_alpha_val",
    "stream_t1": "streamlining_k1", "stream_val": "streamlining_val", "stream_distill": "streamlining",
    "cvp_t1": "cvp_k1", "cvp_val": "cvp_logit_val", "cvp_scalar": "cvp_logit", "cvp_alpha": "cvp_alpha_val",
    "cvp_vec": "cvp_prenl_chan", "cvp_vec_h1": "cvp_prenl_chan_h1", "cvp_vec_ed0.1": "cvp_prenl_chan_obj-ed0.1",
    "cvp_vec_ed1": "cvp_prenl_chan_obj-ed1", "stream_t1_fullcov": "streamlining_k1_fullcov",
    "stream_val_fullcov": "streamlining_val_fullcov", "cvp_t1_fullcov": "cvp_k1_fullcov",
    **{f"la_{k}_{old}": f"la_{k}_{new}" for k in ("diag", "full") for old, new in _UCI_LA},
}
UCI_KEPT = ("map", "mc64", "la_map", "la_diag_glm", "la_full_glm", "laplace")   # stored UCI keys that are current
#   names; laplace: the Laplace fit's record in calibration.json


def uci_method(key: str) -> str:
    """The current name of a stored UCI method key (a current name maps to itself); KeyError for a key outside UCI."""
    if key in UCI:
        return UCI[key]
    if key in UCI_KEPT or key in UCI.values():
        return key
    raise KeyError(f"UCI method key {key!r}: not in the translation table (cvp.evaluation.names.UCI)")


def uci_methods(rows: dict) -> dict:
    """rows ({stored UCI method key: value}: runs_metrics rows, calibration fits, fit lrs) under the current names."""
    return _rename(rows, {k: uci_method(k) for k in rows}, "UCI methods")


def uci_result(d: dict) -> dict:
    """A stored UCI runs_metrics.json under the current names: its rows under "methods", keyed by current names."""
    out = result(d)
    return out | {"methods": uci_methods(out["methods"])}


def uci_predictions(arrays: dict) -> dict:
    """A stored UCI_PREDICTIONS file's arrays under the current names: "methods" as a list of current names, the
    per-method arrays as <method>_mu / <method>_v."""
    out = result(arrays)
    new = [uci_method(str(m)) for m in out["methods"]]
    table = {f"{m}{s}": f"{n}{s}" for m, n in zip(out["methods"], new) for s in ("_mu", "_v")}
    return _rename(out, table, "UCI predictions") | {"methods": new}


CURVE_TOP = {"mc_s": "ref_draws"}
CURVE_ROWS = ("map", "mc_reference")          # a curve json's single rows
CURVE_TABLES = ("curve", "curve_loo")         # a curve json's {m: row} tables


def curve(c: dict) -> dict:
    """A capture's curve json under the new names; one without "schema" has the old names and percent values."""
    old = "schema" not in c
    if not old and c["schema"] not in (SCHEMA_2, SCHEMA):
        raise ValueError(f"curve json schema {c['schema']!r}, not {SCHEMA_2!r} or {SCHEMA!r}")
    out = _rename(c, CURVE_TOP, "curve json") if old else dict(c)
    if "model" in out:
        out["model"] = model(out["model"])
    out |= {k: row(out[k], old) for k in CURVE_ROWS if k in out}
    out |= {k: {m: row(v, old) for m, v in out[k].items()} for k in CURVE_TABLES if k in out}
    return out


def known(key: str) -> str | None:
    """method(key), or None for a key outside the table (a writer may use a new name the table does not list)."""
    try:
        return method(key)
    except KeyError:
        return None


def refuse(r: dict) -> None:
    """Raise when a report to write holds an old model id, an old top-level key, an unknown one, an old method key or an
    old row field."""
    if r.get("model") in MODELS:
        raise KeyError(f"{r['model']} seed {r.get('seed')}: old model id (new: {MODELS[r['model']]!r})")
    top = TOP | TOP_ROWS
    old = sorted(set(r) & set(top))
    unknown = sorted(set(r) - set(TOP_KEYS) - set(top))
    if old or unknown:
        raise KeyError(f"{r.get('model')} seed {r.get('seed')}: old report keys {old} (new: "
            f"{[top[k] for k in old]}), unknown keys {unknown}")
    keys = [*r.get("methods", {}), *r.get("paper_methods", {}), *r.get("paper_methods", {}).values()]
    old = {k: new for k in keys if (new := known(k)) is not None and new != k}
    if old:
        raise KeyError(f"{r.get('model')} seed {r.get('seed')}: old method keys (old: new) {old}")
    rows = [*r.get("methods", {}).values(), r.get("mc_reference", {}), *r.get("mc_curve", {}).values()]
    fields = sorted({k for row in rows for b in [row, *row.get("blocks", [])] if isinstance(b, dict) for k in b}
        & set(FIELDS))
    if fields:
        raise KeyError(f"{r.get('model')} seed {r.get('seed')}: old row fields {fields} (new: "
            f"{[FIELDS[k] for k in fields]})")
