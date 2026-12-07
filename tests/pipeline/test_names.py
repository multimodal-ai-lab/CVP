"""The translation table (cvp.evaluation.names): old reports and curve jsons read under the new names, writers refuse
old names, and every stored report of the tree translates. CPU, seconds."""
import json
import re

import numpy as np
import pytest

from cvp.evaluation import names, reports

OLD = {new: old for old, new in names.TOP_ROWS.items()}   # the old row keys of a stored report


def _old() -> dict:
    """A schema-1 report: old top-level keys, accuracy in percent (rows, blocks, reference, curve)."""
    row = {"kl_to_mc": 0.1, "acc": 90.0, "blocks": [{"acc": 80.0}, {"acc": 100.0}]}
    return {"schema": names.OLD_SCHEMA, "model": "m", "seed": 0, "head": "softmax", "mc_s": 256,
        OLD["methods"]: {"map": row},
        OLD["paper_methods"]: {"map": "map"}, "paper_sizes": {"map_T": {"100": "map"}}, "mc_reference": {"acc": 95.0},
        "mc_curve": {"4": {"acc": 92.0}}, "ed_test_mc_halves": {"curve": {}}, "mi_spearman_reference": "halves",
        OLD["legacy_methods"]: {"old row": {"acc": 50.0}}}


def test_old_report_reads_under_the_new_names():
    new = names.report(_old())
    assert new["schema"] == names.SCHEMA and new["ref_draws"] == 256 and new["ed_floor"] == {"curve": {}}
    assert new["paper_budget"] == {"map_T": {"100": "map"}} and new["mi_spearman_floor"] == "halves"
    assert not set(new) & {*names.TOP, *names.TOP_ROWS}
    assert new["methods"]["map"]["acc"] == 0.9 and [b["acc"] for b in new["methods"]["map"]["blocks"]] == [0.8, 1.0]
    assert (new["mc_reference"]["acc"], new["mc_curve"]["4"]["acc"], new["legacy_methods"]["old row"]["acc"]) == (
        0.95, 0.92, 0.5)
    assert names.report(new) == new   # the current schema passes unchanged


def test_schema_2_report_reads_its_rows_under_the_new_keys():
    """A cvp-report/2 report: current names, its rows under the old row keys (names.TOP_ROWS); nothing else changes."""
    old = {"schema": names.SCHEMA_2, "model": "m", "seed": 0, "head": "softmax", "ref_draws": 256,
        OLD["methods"]: {"cvp_k1": {"acc": 0.9}}, OLD["paper_methods"]: {"cvp_k1": "cvp_k1"}, OLD["legacy_methods"]: {},
        "mc_reference": {}, "mc_curve": {}}
    new = names.report(old)
    assert new["schema"] == names.SCHEMA and new["methods"] == {"cvp_k1": {"acc": 0.9}}
    assert new["paper_methods"] == {"cvp_k1": "cvp_k1"} and new["legacy_methods"] == {}
    assert not set(new) & set(names.TOP_ROWS)
    with pytest.raises(KeyError, match="both map to 'methods'"):
        names.report(old | {"methods": {}})


def test_unknown_and_colliding_keys_raise():
    with pytest.raises(KeyError, match="unknown report keys"):
        names.report(_old() | {"surprise": 1})
    with pytest.raises(KeyError, match="both map to 'ref_draws'"):
        names.report(_old() | {"ref_draws": 128})
    with pytest.raises(ValueError, match="schema"):
        names.report(_old() | {"schema": "cvp-report/0"})


def test_writers_refuse_old_names(monkeypatch, tmp_path):
    monkeypatch.setitem(reports.REPORT_DIRS, "m", str(tmp_path))
    new = names.report(_old())
    with pytest.raises(KeyError, match="old report keys"):
        reports.write("m", 0, {k: v for k, v in new.items() if k not in ("schema", "model", "seed")} | {"mc_s": 1})
    with pytest.raises(KeyError, match="old report keys"):
        reports.write("m", 0, {k: v for k, v in new.items() if k not in ("schema", "model", "seed", "methods")}
            | {OLD["methods"]: new["methods"]})
    reports.write("m", 0, {k: v for k, v in new.items() if k not in ("schema", "model", "seed")})
    assert json.loads(reports.report_path("m", 0).read_text())["schema"] == names.SCHEMA
    assert reports.load("m", 0, "report") == new


def test_curve_json():
    old = {"mc_s": 6, "curve": {"1": {"acc": 50.0}}, "map": {"acc": 40.0}, "mc_reference": {"acc": 60.0}}
    new = names.curve(old)
    assert new["ref_draws"] == 6 and new["curve"]["1"]["acc"] == 0.5 and new["map"]["acc"] == 0.4
    assert new["mc_reference"]["acc"] == 0.6 and names.curve(new | {"schema": names.SCHEMA})["map"]["acc"] == 0.4
    assert names.curve(new | {"schema": names.SCHEMA_2}) == new | {"schema": names.SCHEMA_2}


@pytest.mark.slow
def test_every_stored_report_translates():
    """Every report file of the tree reads under the new names, its model id that of
    its report directory."""
    files = [(m, f) for m, d in reports.REPORT_DIRS.items() for f in (reports.REPO / d).rglob("*_seed*.json")
        if not f.name.endswith(("_curve.json", "_curve_indep.json"))]   # a capture's curve json is not a report
    if not files:
        pytest.skip("no report tree")
    n = 0
    for m, f in files:
        r = json.loads(f.read_text())
        if isinstance(r, dict) and "schema" in r:
            assert names.report(r)["model"] == m, f
            n += 1
    assert n > 0


def test_method_keys():
    """Old method keys map to the grammar's new names; tags stay; new names map to themselves; unknown keys raise."""
    for old, new in (("lora", "bdk"), ("dirof_n100", "pend2_n100"), ("cvp_t1", "cvp_k1"), ("sl_t1", "sl_k1"),
            ("streamlining_t1", "streamlining_k1"), ("streamlining_T1", "streamlining_k1"), ("cvp_pos", "cvp_prenl"),
            ("cvp_chan_n10000_rr1113", "cvp_prenl_chan_n10000_rr1113"), ("cvp_pos_add", "cvp_prenl_offset"),
            ("cvp_layer_add_n10000_lr0.01", "cvp_layer_offset_n10000_lr0.01"), ("cvp_all", "cvp_base"),
            ("attn_value_only_layer_lr0.01", "attvo_layer_lr0.01"), ("act_t1", "act_k1"),
            ("cvp_q_var_lin_every_layer_lr0.01_cap3000_exact", "cvp_q_var_lin_every_layer_lr0.01_cap3000_exact"),
            ("map_t", "map_t"), ("mc4_alpha", "mc4_alpha")):
        assert names.method(old) == new and names.method(new) == new, old
    assert names.old_stems("cvp_prenl_n10000_rr1113x2") == ["cvp_pos_n10000_rr1113x2"]
    assert names.old_stems("pend2_n100_pf") == ["dirof_n100_pf"] and names.old_stems("cvp_layer") == []
    with pytest.raises(KeyError, match="not in the translation table"):
        names.method("cvp_xyz")
    assert names.known("cvp_xyz") is None and names.record("mc2_T_b3") == "mc2_T_b3"
    assert names.record("dirof") == "pend2"


def test_tables():
    """methods() renames a stored {method key: value} table in order and raises on a collision or an unknown key; top()
    renames the old top-level keys."""
    assert list(names.methods({"lora": 1, "map": 2, "cvp_t1": 3})) == ["bdk", "map", "cvp_k1"]
    with pytest.raises(KeyError, match="both map to 'bdk'"):
        names.methods({"lora": 1, "bdk": 2})
    with pytest.raises(KeyError, match="not in the translation table"):
        names.methods({"cvp_xyz": 1})
    stored = {"mc_s": 256, "ed_test_mc_halves": {}, "n_test": 1}
    assert names.top(stored) == {"ref_draws": 256, "ed_floor": {}, "n_test": 1}


def test_old_method_keys_read_and_refused(monkeypatch, tmp_path):
    old = _old() | {OLD["methods"]: {"lora": {"kl_to_mc": 0.1}, "cvp_t1": {"kl_to_mc": 0.2}},
        OLD["paper_methods"]: {"lora": "lora", "cvp_t1": "cvp_t1"}, "paper_sizes": {"lora": {"100": "lora"}}}
    new = names.report(old)
    assert set(new["methods"]) == {"bdk", "cvp_k1"} and new["paper_methods"] == {"bdk": "bdk", "cvp_k1": "cvp_k1"}
    assert new["paper_budget"] == {"bdk": {"100": "bdk"}}
    monkeypatch.setitem(reports.REPORT_DIRS, "m", str(tmp_path))
    body = {k: v for k, v in new.items() if k not in ("schema", "model", "seed")}
    with pytest.raises(KeyError, match="old method keys"):
        reports.write("m", 0, body | {"methods": {"lora": {}}, "paper_methods": {}})
    reports.write("m", 0, body | {"methods": new["methods"] | {"cvp_toy": {}}})   # a new name outside the table


def test_fit_file_under_an_old_name(tmp_path):
    """ModelAdapter.fit_path finds a fit file under the method's old name; the new name wins when both exist."""
    from cvp.pipeline.adapters.base import ModelAdapter
    ad = ModelAdapter()
    ad.dir = lambda: tmp_path
    assert ad.fit_path(0, "bdk") == tmp_path / "fit_bdk_seed0.pt"
    (tmp_path / "fit_lora_seed0.pt").touch()
    assert ad.fit_path(0, "bdk") == tmp_path / "fit_lora_seed0.pt"
    (tmp_path / "fit_bdk_seed0.pt").touch()
    assert ad.fit_path(0, "bdk") == tmp_path / "fit_bdk_seed0.pt"


def test_row_fields(monkeypatch, tmp_path):
    """Old row fields read under their new names (the blocks too); writers refuse them."""
    row = {"entropy_corr": 0.9, "mi_corr": 0.8, "ed_test_h": 0.1, "ed_test_ref_draws": 256, "fit_n": 8000,
        "holdout_n": 2000, "size": 1000, "blocks": [{"ed_test_e": 0.2}]}
    old = _old() | {OLD["methods"]: {"map_T_n1000": row}, OLD["paper_methods"]: {}}
    new = names.report(old)["methods"]["map_T_n1000"]
    assert new == {"entropy_pearson": 0.9, "mi_pearson": 0.8, "ed_h": 0.1, "ed_ref_draws": 256, "n_fit": 8000,
        "n_holdout": 2000, "budget": 1000, "blocks": [{"ed_e": 0.2}]}
    with pytest.raises(KeyError, match="both map to 'n_fit'"):
        names.fields({"fit_n": 1, "n_fit": 2})
    monkeypatch.setitem(reports.REPORT_DIRS, "m", str(tmp_path))
    body = {k: v for k, v in names.report(_old()).items() if k not in ("schema", "model", "seed")}
    with pytest.raises(KeyError, match="old row fields"):
        reports.write("m", 0, body | {"methods": {"map": {"mi_corr": 0.5}}})


def test_report_names(monkeypatch, tmp_path):
    """Old report names read under the new ones (a view's too); the new file wins; writers refuse an old name."""
    assert [names.report_name(n) for n in ("pipeline", "rules", "abl1k", "mc_t", "pipeline_ood_svhn", "report",
        "budget_ood_svhn")] == ["rescore", "abl", "abl_n1000", "mc", "rescore_ood_svhn", "report", "budget_ood_svhn"]
    assert names.old_report_names("rescore_ood_svhn") == ["pipeline_ood_svhn"]
    assert names.old_report_names("budget") == []
    monkeypatch.setitem(reports.REPORT_DIRS, "m", str(tmp_path))
    old = _old()
    (tmp_path / "rules_seed3.json").write_text(json.dumps(old | {"seed": 3}))
    assert reports.report_path("m", 3, "abl").name == "rules_seed3.json" and reports.seeds("m", "abl") == [3]
    assert reports.load("m", 3, "abl")["ref_draws"] == 256
    body = {k: v for k, v in names.report(old).items() if k not in ("schema", "model", "seed")}
    with pytest.raises(ValueError, match="old name"):
        reports.write("m", 3, body, "rules")
    reports.write("m", 3, body, "abl")
    assert reports.report_path("m", 3, "abl").name == "abl_seed3.json"


def test_model_ids(monkeypatch, tmp_path):
    """Every row's id fields give its key <dataset>_<arch>[_<scope>]_<posterior>, a unique short name and a label; a
    stored old id reads as its new id, and a writer refuses it."""
    from cvp.model_table import MODELS, label
    assert all(m == r.id for m, r in MODELS.items()) and len({r.short for r in MODELS.values()}) == len(MODELS)
    assert set(names.MODELS.values()) == set(MODELS) - {"cifar100_vitb16_laplace"}
    assert names.report(_old() | {"model": "arc_c_blob"})["model"] == "arcc_llama2_lora_blob"
    assert names.old_models("arcc_llama2_lora_blob") == ["arc_c_blob"] and names.model("dtd_vitb16_ivon") == (
        "dtd_vitb16_ivon")
    monkeypatch.setitem(reports.REPORT_DIRS, "arc_c_blob", str(tmp_path))
    body = {k: v for k, v in names.report(_old()).items() if k not in ("schema", "model", "seed")}
    with pytest.raises(KeyError, match="old model id"):
        reports.write("arc_c_blob", 0, body)
    assert MODELS["nlvr2_beit3_ivon"].init == "finetune" and MODELS["isic2019_resnet18_ivon"].init == "scratch"
    assert label("cifar100_resnet18wide_ivon") == "CIFAR-100 ResNet-18 (wide)" and all(label(m) for m in MODELS)


UCI_STORED = ("map", "map_val", "mc1000", "mc64", "mc_alpha", "stream_t1", "stream_val", "stream_distill", "cvp_t1",
    "cvp_val", "cvp_alpha", "cvp_scalar", "cvp_vec", "cvp_vec_h1", "cvp_vec_ed0.1", "cvp_vec_ed1", "stream_t1_fullcov",
    "stream_val_fullcov", "cvp_t1_fullcov", "la_map", "laplace", *(f"la_{k}_{m}" for k in ("diag", "full")
        for m in ("glm", "mc", "stream_t1", "stream_val", "cvp_t1", "cvp_val")))   # every key of the stored UCI tree


def test_uci_method_keys():
    """Every stored UCI method key maps to its own current name, a current name to itself, and the part of a name
    outside the UCI-only parts parses under the method grammar; UCI result jsons and prediction files read under the
    current names."""
    new = [names.uci_method(k) for k in UCI_STORED]
    assert len(set(new)) == len(UCI_STORED) and all(names.uci_method(n) == n for n in new)
    uci_only = re.compile(r"la_.*|laplace|.*(_fullcov|_h1|_alpha_val|_obj-ed[0-9.]+)")
    assert all(names.method(n) == n for n in new if not uci_only.fullmatch(n))
    assert [names.uci_method(k) for k in ("stream_t1", "stream_distill", "cvp_vec", "la_full_cvp_val", "mc_alpha")] == [
        "streamlining_k1", "streamlining", "cvp_prenl_chan", "la_full_cvp_logit_val", "mc8000_alpha_val"]
    with pytest.raises(KeyError, match="not in the translation table"):
        names.uci_method("cvp_xyz")
    with pytest.raises(KeyError, match="both map to 'cvp_k1'"):
        names.uci_methods({"cvp_t1": 1, "cvp_k1": 2})
    stored = {"sigma": 1.0, "arms": {"stream_t1": {"nlpd": 1.0}, "mc1000": {"nlpd": 0.9}}}
    assert names.uci_result(stored) == {"sigma": 1.0, "methods": {"streamlining_k1": {"nlpd": 1.0},
        "mc8000": {"nlpd": 0.9}}}
    arrays = {"arms": np.array(["map", "cvp_t1"]), "idx": 0, "map_mu": 1, "map_v": 2, "cvp_t1_mu": 3, "cvp_t1_v": 4}
    assert names.uci_predictions(arrays) == {"methods": ["map", "cvp_k1"], "idx": 0, "map_mu": 1, "map_v": 2,
        "cvp_k1_mu": 3, "cvp_k1_v": 4}


@pytest.mark.slow
def test_every_stored_uci_file_translates():
    """Every UCI result json, fit file and prediction file of the tree reads under the current names."""
    tree = sorted((reports.REPO / "results").glob("uci_*/seed*"))
    if not tree:
        pytest.skip("no UCI tree")
    for d in tree:
        for f in d.glob("*_metrics/runs_metrics.json"):
            assert set(names.uci_result(json.loads(f.read_text()))["methods"]) <= set(names.UCI.values()) | set(
                names.UCI_KEPT), f
        for f in d.glob("validate_metrics/calibration.json"):
            names.uci_methods(json.loads(f.read_text())["fits"])
        for f in d.glob("validate_metrics/fit_lr.json"):
            names.uci_methods(json.loads(f.read_text()))
        for f in d.glob(f"test_samples/{names.UCI_PREDICTIONS}"):
            with np.load(f) as z:
                names.uci_predictions({k: z[k] for k in z.files})
