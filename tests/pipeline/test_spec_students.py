"""The spec students, CPU.

    loss        on random batches the method's objective (methods.student.make_student on a StudentNet with a dotted
                head, the teacher looked up by pool row) equals the old scripts' (their Linear-only LoRA injection,
                students.Student / students.SigmoidLEDD on the teacher looked up by dataset id, the LoRA
                students' soft-target CE / the VQA specs' mean_loss), with the old state mapped by
                spec.saved_student_state; the predict-only students' outputs equal the old ones
    conformance a spec-like fake adapter (StudentNet, dotted head, stored methods, spec's stored-fit methods) fits a
                student through the method, saves it the old scripts' way, and the driver scores the saved weights (the
                stored fit) under the softmax and sigmoid heads, on the model's test set and on an unlabelled view;
                a view that moves the fits has no stored fit, a view no stored predictive
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fake import CPU, FakeAdapter, make_inputs
from test_method_conformance import small  # noqa: F401  (the shrunk fit budgets, a fixture)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cvp.evaluation import heads, reports
from cvp.pipeline import capture, config, fitting as FIT, score as SC, views
from cvp.pipeline.adapters import base as AD, spec as CS
from cvp.pipeline.methods import base as B, student_models as ST
from cvp.pipeline.methods.student import StudentMethod, make_student, student_outputs

K, N, B_SIZE = 7, 40, 8
PATTERNS = ("enc", "classifier.0", "classifier.3")   # LoRA on every linear, as PLACEMENTS["all"]
STATE_KEYS = (".lora_", ".student_")                 # what the old scripts' best_state keeps


class OldLoRALinear(nn.Module):
    """The old scripts' LoRA layer: y = W x + b + s * B(A x), B starting at zero."""

    def __init__(self, base: nn.Linear, rank: int, scaling: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.scaling = scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))


def old_inject_lora(model: nn.Module, patterns: tuple, rank: int, scaling: float) -> None:
    """The old scripts' injection: an OldLoRALinear on every nn.Linear whose path contains one of `patterns`."""
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and any(p in n for p in patterns)]
    for name, mod in targets:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], OldLoRALinear(mod, rank, scaling))
    for n, p in model.named_parameters():
        p.requires_grad_(".lora_" in n)


class ToyMean(nn.Module):
    """A spec mean model in miniature: forward_logits, the answer linear at classifier.3 (the VQA specs')."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(4, 6)
        self.classifier = nn.Sequential(nn.Linear(6, 6), nn.GELU(), nn.Identity(), nn.Linear(6, K))

    def forward_logits(self, x):
        return self.classifier(torch.tanh(self.enc(x)))


def teachers(tmp_path, head: str):
    """(the old teacher file keyed by dataset id, the pipeline's keyed by pool row, the dataset ids of the rows)."""
    g = torch.Generator().manual_seed(1)
    z = 2 * torch.randn(N, K, generator=g, dtype=torch.float64)
    probs = torch.sigmoid(z) if head == "sigmoid" else torch.softmax(z, -1)
    m = z if head == "sigmoid" else torch.log_softmax(z, -1)
    arrays = {"probs": probs.float().numpy(), "probs_f64": probs.numpy(), "logit_mean": m.float().numpy(),
        "logit_var": (0.1 + torch.rand(N, K, generator=g)).numpy(), "mkl_official": (0.01 + torch.rand(N,
        generator=g, dtype=torch.float64)).numpy()}
    ids = 1000 + torch.randperm(N, generator=g).numpy()
    norm = "none" if head == "sigmoid" else "log_softmax"
    old, new = tmp_path / f"old_{head}.npz", tmp_path / f"new_{head}.npz"
    order = np.argsort(ids)   # the old file in another row order: every lookup goes by id
    np.savez(old, question_id=ids[order], logit_normalisation=norm, **{k: v[order] for k, v in arrays.items()})
    np.savez(new, question_id=np.arange(N), dataset_id=ids, logit_normalisation=norm, **arrays)
    return old, new, ids


def old_targets(path):
    with np.load(path) as z:
        row = {int(q): i for i, q in enumerate(z["question_id"])}
        p = torch.as_tensor(z["probs"])
    return lambda q: p[[row[int(i)] for i in q]]


@pytest.mark.parametrize("head,method", [("softmax", "bdk"), ("softmax", "ledd"), ("softmax", "pend2"),
    ("sigmoid", "bdk"), ("sigmoid", "ledd")])
def test_loss_and_outputs_equal_the_old_scripts(head, method, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "NOISE", "cuda")   # the old scripts' torch draws
    old_file, new_file, ids = teachers(tmp_path, head)
    torch.manual_seed(0)
    base = ToyMean()
    old = copy.deepcopy(base)
    old_inject_lora(old, PATTERNS, 16, 1.0)
    targets = old_targets(old_file)
    student = None
    if method == "ledd" and head == "sigmoid":
        student = ST.SigmoidLEDD(old.classifier, old.forward_logits, "3", K, targets, str(old_file), "probs", CPU)
    elif method != "bdk":
        kind = {"ledd": "gauss_ledd_norm", "pend2": "dirichlet_official"}[method]
        student = ST.Student(kind, old.classifier, old.forward_logits, "3", K, targets, str(old_file), "probs", CPU)
    with torch.no_grad():   # a trained state: every adapter and head weight away from its init
        for k, v in old.named_parameters():
            if any(s in k for s in STATE_KEYS):
                v.copy_(0.3 * torch.randn_like(v))
    saved = {k: v.clone() for k, v in old.state_dict().items() if any(s in k for s in STATE_KEYS)}

    ad = SimpleNamespace(model="toy", head=head, n_classes=K, lora_patterns=PATTERNS, head_attr="model.classifier.3")
    net, loss, _ = make_student(ad, method, CS.StudentNet(base), FIT.Teacher(new_file, CPU), CPU)
    ST.load_student_state(method, net, CS.saved_student_state(saved), CPU)
    g = torch.Generator().manual_seed(2)
    for _ in range(3):
        rows = torch.randperm(N, generator=g)[:B_SIZE]
        x = torch.randn(B_SIZE, 4, generator=g)
        q = torch.as_tensor(ids)[rows]
        if student is not None:
            want = student.loss(x, q, True).mean()
        elif head == "sigmoid":   # calib_spec_viltvqa.mean_loss(logits, targets, 1.0)
            want = F.binary_cross_entropy(torch.sigmoid(old.forward_logits(x)).clamp(1e-7, 1 - 1e-7), targets(q),
                reduction="none").sum(-1).mean()
        else:
            want = -(targets(q) * F.log_softmax(old.forward_logits(x), -1)).sum(-1).mean()
        got = loss((x, None, rows))
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)

    x = torch.randn(B_SIZE, 4, generator=g)   # predict: a student that reads no teacher, the same outputs
    pnet, _, pstudent = make_student(ad, method, CS.StudentNet(base), None, CPU)
    ST.load_student_state(method, pnet, CS.saved_student_state(saved), CPU)
    with torch.no_grad():
        if student is None:
            torch.testing.assert_close(pnet(x), old.forward_logits(x), rtol=1e-6, atol=1e-6)
            return
        student.reset()
        pstudent.reset()
        want, got = student.outputs(x), pstudent.outputs(x)
    assert set(got) == set(want)
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("head", ("softmax", "sigmoid"))
def test_bdk_predicts_its_heads_predictive(head):
    """A bdk student's probs are heads.probs of its logits: per answer under the sigmoid head, not a softmax."""
    net, x = nn.Linear(4, K), torch.randn(N, 4, generator=torch.Generator().manual_seed(3))
    got = student_outputs(net, None, DataLoader(TensorDataset(x), batch_size=B_SIZE), CPU, head)["probs"]
    with torch.no_grad():
        torch.testing.assert_close(got, heads.probs(head, net(x)), rtol=1e-6, atol=1e-7)


class FakeMean(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward_logits(self, x):
        return self.net(x)


class FakeSpec(FakeAdapter):
    """The fake adapter as a spec model: the students on a StudentNet (dotted head), stored methods, and
    SpecAdapter's own stored-fit / stored-predictive methods over <REPO>/<tree>/seed<N>/test_samples/run_<method>*."""
    head_attr = "model.net.2"
    lora_patterns = ("net.0", "net.2")
    run_file, stored_file = CS.SpecAdapter.run_file, CS.SpecAdapter.stored_file
    stored_fit_source, stored_fit = CS.SpecAdapter.stored_fit_source, CS.SpecAdapter.stored_fit
    stored_source = CS.SpecAdapter.stored_source
    ported_flops = CS.SpecAdapter.ported_flops

    def student_run(self, seed, method):
        return f"run_{method}"

    def student_net(self, seed, dev):
        return CS.StudentNet(FakeMean(self.load_map(seed, dev)))


@pytest.mark.parametrize("head", (pytest.param("softmax", marks=pytest.mark.slow), "sigmoid"))   # softmax: ~4 s
def test_saved_student_scores_through_the_driver(head, tmp_path, monkeypatch, small):  # noqa: F811
    root = tmp_path / "m"
    ad = FakeSpec(root, head, "ivon", n_classes=40 if head == "sigmoid" else 5)
    ad.model, ad.m_values = f"fake_spec_{head}", (1, 2, 4, 8, 16)
    ad.stored_methods = ("bdk", "ledd") if head == "sigmoid" else ("bdk", "ledd", "pend2")
    ad.cfg = SimpleNamespace(tree="m")
    root.mkdir()
    monkeypatch.setitem(reports.REPORT_DIRS, ad.model, str(root))
    monkeypatch.setattr(CS, "REPO", tmp_path)
    make_inputs(ad)
    methods = [StudentMethod(a, a) for a in ad.stored_methods]
    row = {"flops_rel": 1.0}   # THE report: the ported paper rows the stored methods' FLOP table reads (port_flops)
    reports.write(ad.model, 0, {"head": head, "methods": {a.name: row for a in methods} | {"cvp": row, "map_T": row},
        "paper_methods": {a: a for a in (*ad.stored_methods, "cvp", "map_T")}, "mc_reference": {"nll": 1.0},
        "mc_curve": {"1": {}}, "ed_floor": {"curve": {}}})
    saved = root / "seed0" / "test_samples"
    saved.mkdir(parents=True)
    fits = {}
    for method in methods:
        assert SC.method_fit(ad, 0, method) == ("no input", None)   # nothing saved yet
        torch.manual_seed(0)
        fits[method.name] = method.fit(ad, 0, CPU)   # a new student (the driver never refits a stored one)
        state = {k.removeprefix("model."): v * FIT.HEAD_LR_MULT if ".student_std." in k else v
            for k, v in fits[method.name]["state"].items()}   # saved the old scripts' way
        torch.save(state, saved / f"run_{method.name}__lora_state.pt")
        rel = f"m/seed0/test_samples/run_{method.name}__lora_state.pt"
        assert ad.stored_fit_source(0, method.name) == rel and ad.stored_source(0, method.name) is None
        skip, fit = SC.method_fit(ad, 0, method)
        assert skip is None and fit["stored_state"] == rel
        for k, v in fits[method.name]["state"].items():
            torch.testing.assert_close(fit["state"][k], v, rtol=1e-6, atol=0)
    SC.score(ad, 0, CPU, methods, "conf", False)   # reports.write_run: every row holds required(head)
    rep = reports.load(ad.model, 0, "conf")
    ctx = B.Context(ad, 0, CPU, None, None, None)
    for method in methods:
        r = rep["methods"][method.name]
        assert r["fit_sig"] == ["stored_state", f"m/seed0/test_samples/run_{method.name}__lora_state.pt"]
        assert r["fit_file"] == f"run_{method.name}__lora_state.pt" and r["ed_h"] is not None
        got, want = (method.predict(ad, 0, f, ctx)[method.name]
            for f in (SC.method_fit(ad, 0, method)[1], fits[method.name]))
        torch.testing.assert_close(got.q, want.q, rtol=1e-5, atol=1e-6)   # the saved weights predict as the fit

    moved = views.derive(ad, views.View("alpha2", True, capture.REF_STREAM), dir=lambda: root / "alpha2")
    assert moved.stored_fit_source(0, "bdk") is None   # another posterior: the saved weights are not its fits
    if head == "sigmoid":
        return
    xo = 3 * torch.randn(ad.n, 4, generator=torch.Generator().manual_seed(1))
    v = views.derive(ad, views.View("ood_toy", False, 3, ((), 0)),
        test_images=lambda seed: TensorDataset(xo, torch.full((ad.n,), -1)))
    assert v.stored_fit_source(0, "bdk") is not None
    capture.test(v, 0, CPU)
    SC.score(v, 0, CPU, methods, views.report_name(v, "rescore"), False)
    rep = reports.load(ad.model, 0, "rescore_ood_toy")
    assert set(rep["methods"]) == set(ad.stored_methods) and rep["labelled"] is False
    for name, r in rep["methods"].items():
        reports.check_row(r, name, reports.required("softmax", labelled=False))
        assert r["fit_sig"][0] == "stored_state"


def test_spec_adapter_students_are_wired():
    """Every spec model: STUDENTS' patterns and head, the head inside StudentNet."""
    from cvp.pipeline import adapters
    for model in ("cifar10_vitsubtiny_ivon", "cifar100_vitb16_ivon", "nlvr2_beit3_ivon", "vqav2_vilt_ivon",
            "vqav2_beit3_ivon", "cifar100_vitb16_laplace"):
        ad = adapters.get(model)
        patterns, head = CS.STUDENTS[ad.cfg.spec]
        assert ad.lora_patterns == patterns and ad.head_attr == f"model.{head}"
        assert isinstance(ad, AD.ModelAdapter) and type(ad).student_net is not AD.ModelAdapter.student_net
