"""The pipeline tests' CPU adapter: a 2-layer net (Linear 4 -> 6, GELU,
Linear 6 -> K) with an IVON-like posterior or *_var variances, its 30 rows in memory, and a tiny CVP twin with three
scale sites (LinearLayerCVP, VarianceScale "hidden", the GELU's moments, VarianceScale "act", LinearLayerCVP,
VarianceScale "logit"), which compiles a Placement through placement.apply_scales (a legacy mode string: its
PLACEMENTS entry). Rules: "cvp" (GELU by quadrature, sampled readout) / "streamlining" (GELU by the delta method,
probit readout)."""
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvp.evaluation import reports
from cvp.models.cvp.config import FinalSoftmaxApproximation, config as cvp_config
from cvp.models.cvp.generic import ElementwiseCVP, VarianceScale
from cvp.models.cvp.linear import LinearLayerCVP
from cvp.models.cvp.pair import ParamPair
from cvp.pipeline import placement as P
from cvp.pipeline.adapters.base import ModelAdapter, NamedVariances


class FakeTwin(nn.Module):
    def __init__(self, net: nn.Sequential, var: dict, act: str):
        super().__init__()
        self.l1, self.l2 = (LinearLayerCVP(m.in_features, m.out_features) for m in (net[0], net[2]))
        with torch.no_grad():
            for i, lin in (("0", self.l1), ("2", self.l2)):
                lin.weight.copy_(net.get_submodule(i).weight)
                lin.bias.copy_(net.get_submodule(i).bias)
                lin.weight_var.copy_(var[f"{i}.weight"])
                lin.bias_var.copy_(var[f"{i}.bias"])
        self.hidden, self.act_out = VarianceScale(net[0].out_features), VarianceScale(net[0].out_features)
        self.act = ElementwiseCVP(F.gelu, act)
        self.logit = VarianceScale(net[2].out_features)
        self.register_buffer("_mask", torch.ones(3))   # fitting's printout reads it (ivon_cnn.CVPNet's)
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def log_T_vec(self) -> list:
        return [m.log_T for m in self.positions()]

    def forward(self, x: torch.Tensor) -> ParamPair:
        return self.logit(self.l2(self.act_out(self.act(self.hidden(self.l1(ParamPair.from_mean(x)))))))

    def positions(self) -> list:
        return [self.hidden, self.act_out, self.logit]

    def n_temperatures(self) -> int:
        return sum(m.log_T.numel() for m in self.positions() if m.log_T.requires_grad)


def vqa_labels(n: int, n_classes: int) -> torch.Tensor:
    """Dense soft VQA labels [n, n_classes]: 1-10 answers per row with scores 0.3 / 0.6 / 0.9 / 1.0 (the sigmoid
    head's dataset labels; make_inputs stores them sparse)."""
    g = torch.Generator().manual_seed(6)
    y = torch.zeros(n, n_classes)
    for i in range(n):
        cols = torch.randperm(n_classes, generator=g)[:int(torch.randint(1, 11, (1,), generator=g))]
        y[i, cols] = torch.tensor([0.3, 0.6, 0.9, 1.0])[torch.randint(0, 4, (len(cols),), generator=g)]
    return y


class FakeAdapter(ModelAdapter):
    """A CPU adapter: the capture steps, every method, the driver."""
    model = "cifar10_resnet20_ivon"
    mc_batch = 7
    num_workers = 0
    fit_n = "all"
    head_attr = "2"
    lora_patterns = ("0",)
    teacher_draws = ref_draws = 32

    def __init__(self, root, head="softmax", posterior="ivon", n=30, n_classes=5):
        self.root, self.head, self.posterior, self.n, self.n_classes = root, head, posterior, n, n_classes
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 4, generator=g)
        self.y = torch.randint(0, n_classes, (n,), generator=g) if head != "sigmoid" else vqa_labels(n, n_classes)
        self.rules = "cvp"

    def dir(self):
        return self.root

    def checkpoint(self, seed):   # no file: the network lives in load()
        return self.root / f"net_seed{seed}.pt"

    def load(self, seed, dev):
        torch.manual_seed(123)
        net = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.GELU(), torch.nn.Linear(6, self.n_classes))
        for p in net.parameters():
            p.requires_grad_(False)
        if self.posterior == "ivon":
            groups = [{"params": [p], "ess": 50.0, "hess": torch.rand(p.numel(), generator=torch.Generator()
                .manual_seed(i)) + 0.5, "weight_decay": 1e-3} for i, p in enumerate(net.parameters())]
            return net.to(dev), SimpleNamespace(param_groups=groups)
        return net.to(dev), NamedVariances(net, {n: 0.01 * torch.ones_like(p) for n, p in net.named_parameters()})

    def variances(self, post) -> dict:
        if self.posterior == "ivon":
            names = [f"{i}.{k}" for i in ("0", "2") for k in ("weight", "bias")]
            return {n: 1 / (g["ess"] * (g["hess"] + g["weight_decay"])).reshape(g["params"][0].shape)
                for n, g in zip(names, post.param_groups)}
        return post.variances

    def train_images(self, seed):
        return torch.utils.data.TensorDataset(self.x, self.y)

    def test_images(self, seed):
        return torch.utils.data.TensorDataset(self.x, self.y)

    def write_testref(self, seed):
        g = torch.Generator().manual_seed(9)
        z = torch.randn(self.n, self.n_classes, generator=g)
        p = torch.sigmoid(z) if self.head == "sigmoid" else torch.softmax(z, -1)
        np.savez(self.testref_path(seed), question_id=np.arange(self.n), mean_probs=p.numpy())

    # ── twin ─────────────────────────────────────────────────────────────────

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        self.rules = rules
        cvp_config.final_softmax_method = {"cvp": FinalSoftmaxApproximation.SAMPLING,
            "streamlining": FinalSoftmaxApproximation.PROBIT}[rules]
        cvp_config.final_softmax_samples = n_draws

    def sites(self, seed):
        k = self.n_classes
        return [P.Site("hidden", "act_in", 6, ("base",)), P.Site("act_out", "act_out", 6, ("base",)),
            P.Site("logit", "logit", k, ("base",))]

    def build_twin(self, seed, dev, scales):
        net, post = self.load(seed, dev)
        twin = FakeTwin(net, self.variances(post), "quadrature" if self.rules == "cvp" else "delta").to(dev).eval()
        if scales is not None:
            pl = P.PLACEMENTS[scales] if isinstance(scales, str) else scales
            P.apply_scales(twin.positions(), [P.picks(pl, s) for s in self.sites(seed)], pl)
        return twin

    def temperature_state(self, twin) -> dict:
        return {i: m.log_T.detach().cpu().clone() for i, m in enumerate(twin.positions())}

    def load_temperatures(self, twin, state: dict) -> None:
        pos = twin.positions()
        with torch.no_grad():
            for i, v in state.items():
                if pos[i].log_T.shape != v.shape:
                    raise RuntimeError(f"position {i}: fitted {tuple(v.shape)}, twin {tuple(pos[i].log_T.shape)}")
                pos[i].log_T.copy_(v)

    def probit(self, pair) -> torch.Tensor:
        if self.head != "sigmoid":
            return super().probit(pair)
        return torch.sigmoid(pair.mean / (1 + math.pi / 8 * pair.var).sqrt())


CPU = torch.device("cpu")


@torch.no_grad()
def make_inputs(ad: FakeAdapter, seed: int = 0) -> None:
    """Every file the driver reads, in ad.dir(): the softmax / choice heads through capture.teacher and capture.test
    (under the softmax head: the choice head's arithmetic is the softmax's; the caller narrows capture.CURVE_DRAWS),
    the sigmoid head written here (the MC teacher with its raw-logit moments and the reference of the network, sparse
    soft labels, a one-row curve)
    plus capture.refdraws; and a minimal THE report (paper rows cvp / map_T, which the MC-m cost block reads)."""
    from cvp.evaluation import fidelity, heads, reports
    from cvp.pipeline import capture
    if ad.head != "sigmoid":
        head, ad.head = ad.head, "softmax"
        try:
            capture.teacher(ad, seed, CPU)
            capture.test(ad, seed, CPU)
        finally:
            ad.head = head
    else:
        net, post = ad.load(seed, CPU)
        sampler = ad.sampler(post, CPU)
        capture.seed_draws(sampler, 5)
        draws, logits = [], []
        for _ in range(ad.ref_draws):
            with sampler.draw():
                logits.append(net(ad.x).double())
                draws.append(torch.sigmoid(logits[-1]))
        draws, logits = torch.stack(draws, 1), torch.stack(logits, 1)
        mean = draws.mean(1)
        idx, score = heads.sparse_labels(ad.y)
        np.savez(ad.teacher_path(seed), question_id=np.arange(ad.n), probs=mean.float().numpy(),
            probs_f64=mean.numpy(), logit_mean=logits.mean(1).float().numpy(),   # the raw-logit moments: L-EDD's
            logit_var=logits.var(1, unbiased=False).float().numpy(), logit_normalisation="none")   # target
        np.savez(ad.testref_path(seed), question_id=np.arange(ad.n), labels=idx, label_scores=score,
            mean_probs=mean.float().numpy(), mean_sample_entropy=fidelity.bern_entropy(draws.float()).mean(1).numpy(),
            map_probs=torch.sigmoid(net(ad.x)).numpy())
        ad.curve_path(seed).write_text('{"curve": {"1": {"kl_to_mc": 0.0}}, "mc_reference": {}}')
        capture.refdraws(ad, seed, CPU)
    row = {"flops_rel": 1.0}
    reports.write(ad.model, seed, {"head": ad.head, "methods": {"cvp": row, "map_T": row}, "paper_methods": {"cvp": "cvp",
        "map_T": "map_T"}, "mc_reference": {"nll": 1.0}, "mc_curve": {"1": {}}, "ed_floor": {"curve": {}}})


def fake_model(root, head: str, monkeypatch, name: str) -> FakeAdapter:
    """A FakeAdapter in the new folder root named `name` (MC-m values 1-16; the sigmoid head with 40 classes), its
    report dir root, its inputs made."""
    ad = FakeAdapter(root, head, "ivon", n_classes=40 if head == "sigmoid" else 5)
    ad.model, ad.m_values = name, (1, 2, 4, 8, 16)
    root.mkdir()
    monkeypatch.setitem(reports.REPORT_DIRS, name, str(root))
    make_inputs(ad)
    return ad
