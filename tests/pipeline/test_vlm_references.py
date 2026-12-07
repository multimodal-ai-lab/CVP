"""CPU checks of the VLM adapters' references: the port reading the full budget, the port's curve from
SpecModel.curve, MAP + VS's cost in port_flops and the L-EDD student's saved logit mean. The reference, teacher and
student-run paths are checked in test_mc_config.py."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cvp.evaluation import heads
from cvp.pipeline import score as SC
from cvp.pipeline.adapters import spec
from cvp.pipeline.adapters.base import MCCapture


def test_reference_reads_the_full_budget(tmp_path):
    """The "vqa" reference: probs (all draws) and mi, rows sorted by question id, s from s_samples."""
    g = np.random.default_rng(0)
    p = g.uniform(0.01, 0.99, (5, 7)).astype(np.float32)
    mi = g.uniform(0, 0.1, 5).astype(np.float32)
    qid = np.array([40, 10, 30, 20, 50])
    np.savez(tmp_path / "ref_seed2_mc256_combined.npz", question_id=qid, probs=p, mi=mi, probs_m128=p * 0,
        s_samples=256)
    cap = MCCapture((str(tmp_path / "ref_seed2_mc256_combined.npz"),), 256, prefixes=False)
    ad = SimpleNamespace(cfg=SimpleNamespace(reference_kind="vqa"), ref_draws=256, test_capture=lambda seed: cap)
    ref = spec._reference(ad, 2)
    order = np.argsort(qid)
    assert ref["key"] == "probs" and ref["s"] == 256 and np.array_equal(ref["ids"], qid[order])
    assert torch.allclose(ref["mean"], torch.as_tensor(p[order]))
    assert torch.allclose(ref["ent"], heads.entropy("sigmoid", torch.as_tensor(p[order])) - torch.as_tensor(mi[order]))


def test_port_curve_from_the_spec_curve(tmp_path):
    curve = {"1": {"kl_to_mc": 0.2, "mi_corr": float("nan")}, "64": {"kl_to_mc": 0.004}}
    (tmp_path / "curve_seed3.json").write_text(json.dumps({"seed": 3, "mc_samples": 256, "curve": curve}))
    ad = SimpleNamespace(curve_source=lambda seed: str(tmp_path / f"curve_seed{seed}.json"))
    out = spec.port_curve(ad, 3, 256)
    assert out["curve"].keys() == curve.keys() and out["curve"]["64"] == curve["64"] and out["mc_reference"] == {}
    with pytest.raises(RuntimeError, match="MC-256, the reference holds MC-128"):
        spec.port_curve(ad, 3, 128)


def test_port_flops_gives_map_vs_the_map_cost():
    port = {"paper_methods": {"map": "map", "cvp": "c"}, "methods": {"map": {"flops_rel": 1.0}, "c": {"flops_rel": 2.5}}}
    assert SC.port_flops(port, ["map", "map_VS", "cvp"])["relative_to_map"] == {"map": 1.0, "map_VS": 1.0,
        "cvp": 2.5}
    with pytest.raises(RuntimeError, match="bdk"):
        SC.port_flops(port, ["bdk"])


def test_ledd_outputs_carry_the_logit_mean(tmp_path):
    """students.SigmoidLEDD.outputs saves mu (logit_mean) beside its variance: the energy distance of the stored VQA
    L-EDD student needs both."""
    from cvp.pipeline.methods.student_models import SigmoidLEDD
    n, k = 4, 3
    np.savez(tmp_path / "lmom.npz", question_id=np.arange(n), logit_mean=np.zeros((n, k), np.float32),
        logit_var=np.ones((n, k), np.float32), logit_normalisation="none")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(5, k))
    student = SigmoidLEDD(model, lambda x: model(x), "0", k, None, str(tmp_path / "lmom.npz"), "probs", "cpu")
    student.reset()
    x = torch.randn(n, 5)
    out = student.outputs(x)
    assert torch.allclose(out["logit_mean"], model(x)) and torch.allclose(out["probs_det"], torch.sigmoid(model(x)))
    assert out["logit_var"].shape == (n, k)
