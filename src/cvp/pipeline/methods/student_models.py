"""The distilled students the pipeline fits and scores, and the LoRA modules they train.

Student: L-EDD (gauss_ledd_norm, a Gaussian logit head) and Proxy-EnD2 (dirichlet_official) on the softmax and
choice heads, with their teacher-target readers. SigmoidLEDD: L-EDD on the VQA head. inject_lora puts LoRALinear /
LoRAConv2d into a network; load_student_state writes a fitted state back.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvp.sampling.counter_rng import STREAMS, CounterStream, rows_normal

STUDENTS          = ("gauss_ledd_norm", "dirichlet_official")   # L-EDD / Proxy-EnD2
GAUSS_SIGMA0      = 1e-2        # initial logit std of every class (head weight 0, softplus bias); 1e-3 / 1e-2 / 1e-1
GAUSS_NLL_LOGVAR0 = 0.0         # initial log-variance of every logit (sigma 1, the teacher's tail-class scale;
                                # a 1e-2 start leaves the NLL ~1e5x too steep and the head ~10 nats to travel). -9.2 / 0 / 1
LEDD_BETA         = 0.1         # weight of the Gaussian NLL beside the CE (L-EDD's beta); 0.1 / 1
PROXY_EPS         = 1.19e-7     # dirichlet_official: the official beta0 denominator epsilon (float32 machine epsilon)
EVAL_DRAWS        = 1000        # draws per image at evaluation AND on the early-stopping holdout (every CVP method's count)
EVAL_SEED         = 0           # the evaluation generator is reset to this at the start of every pass


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


class LogitStdHead(nn.Module):
    """The classifier plus a per-class logit spread head on the same input features. log_var = False (gauss):
    std = softplus(W x + b), b = softplus^-1(GAUSS_SIGMA0); log_var = True (gauss_nll): log-variance s = W x + b,
    b = GAUSS_NLL_LOGVAR0. W = 0 at init, so the spread starts flat across images and classes."""

    def __init__(self, head: nn.Module, in_features: int, n_classes: int, log_var: bool = False):
        super().__init__()
        self.head, self.log_var = head, log_var
        self.student_std = nn.Linear(in_features, n_classes)
        nn.init.zeros_(self.student_std.weight)
        nn.init.constant_(self.student_std.bias,
            GAUSS_NLL_LOGVAR0 if log_var else math.log(math.expm1(GAUSS_SIGMA0)))
        w = next(head.parameters())
        self.student_std.to(w.device, w.dtype)
        self.std = self.logvar = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.student_std(x)
        if self.log_var:
            self.logvar, self.std = out, (0.5 * out).exp()
        else:
            self.std = F.softplus(out)
        return self.head(x)


def dirichlet_mi(alpha: torch.Tensor) -> torch.Tensor:
    """Closed-form I[y, pi] of Dir(alpha): H[alpha / alpha0] - E_pi[H[pi]],
    E_pi[H[pi]] = -sum_k (alpha_k / alpha0) (psi(alpha_k + 1) - psi(alpha0 + 1))."""
    a0 = alpha.sum(-1, keepdim=True)
    p = alpha / a0
    return entropy(p) + (p * (torch.digamma(alpha + 1) - torch.digamma(a0 + 1))).sum(-1)


class TeacherLogitMoments:
    """The teacher's per-class mean m and variance v [N, K] (float32, on device) of the LSE-normalised logits over its
    draws, looked up BY ID from the same comma-separated files the spec's teacher reads (--logit_moments captures)."""

    def __init__(self, teacher_file: str, teacher_key: str, device):
        if teacher_key != "probs":
            raise SystemExit(f"gauss_nll: the logit moments cover the capture's full draw budget, not {teacher_key!r}")
        rows, ms, vs = {}, [], []
        for path in teacher_file.split(","):
            z = np.load(path)
            if "logit_mean" not in z.files or str(z["logit_normalisation"]) != "log_softmax":
                raise SystemExit(f"gauss_nll: {path} has no log-softmax logit moments (it holds {sorted(z.files)}); "
                    "recapture the teacher with --logit_moments")
            off = sum(len(m) for m in ms)
            rows.update({int(q): off + i for i, q in enumerate(z["question_id"])})
            ms.append(torch.as_tensor(z["logit_mean"])); vs.append(torch.as_tensor(z["logit_var"]))
        self.rows, self.m, self.v = rows, torch.cat(ms).to(device), torch.cat(vs).to(device)
        if not (self.v > 0).all():
            raise SystemExit(f"gauss_nll: {int((self.v <= 0).sum())} teacher logit variances are 0 — ln v is undefined")
        q = np.percentile(self.v.sqrt().cpu().numpy(), [1, 50, 99])
        print(f"  teacher logit moments: {len(rows)} rows, logit std p1 / p50 / p99 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}",
            flush=True)

    def __call__(self, question_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = [self.rows.get(int(q)) for q in question_ids.tolist()]
        if any(i is None for i in idx):
            raise SystemExit(f"teacher logit moments miss {sum(i is None for i in idx)}/{len(idx)} of this batch's ids")
        idx = torch.as_tensor(idx, device=self.m.device)
        return self.m[idx], self.v[idx]


class ProxyOfficial:
    """The official Proxy-EnD2 target per teacher row, BY ID: pbar [N, K] (float64, probs_f64) and beta0 [N] =
    (K - 1) / (2 mkl + PROXY_EPS), mkl = the teacher's `mkl_official` (Eq. 17's mean member KL(pbar || pi_s)). No cap,
    no floor. A teacher without `mkl_official` is refused, whatever its `mkl` holds (the MI in older captures)."""

    def __init__(self, teacher_file: str, device):
        rows, pbars, mkls = {}, [], []
        for path in teacher_file.split(","):
            z = np.load(path)
            if "mkl_official" not in z.files or "probs_f64" not in z.files:
                raise SystemExit(f"dirichlet_official: {path} has no mkl_official / probs_f64: recapture it with the "
                    "current writers (the official statistic under mkl_official; an older `mkl` may be the MI)")
            off = sum(len(b) for b in pbars)
            rows.update({int(q): off + i for i, q in enumerate(z["question_id"])})
            pbars.append(torch.as_tensor(z["probs_f64"], dtype=torch.float64))
            mkls.append(torch.as_tensor(z["mkl_official"]))
        mkl = torch.cat(mkls).double()
        self.rows, self.pbar = rows, torch.cat(pbars).to(device)
        self.beta0 = ((self.pbar.shape[-1] - 1) / (2 * mkl + PROXY_EPS)).to(device)
        q = np.percentile(self.beta0.cpu().numpy(), [1, 50, 99])
        print(f"  official proxy target: {len(rows)} rows, {int((mkl <= 0).sum())} with mkl <= 0 (min {mkl.min():.3g}); "
            f"beta0 p1 / p50 / p99 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}, max {self.beta0.max():.3g}", flush=True)

    def __call__(self, question_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = [self.rows.get(int(q)) for q in question_ids.tolist()]
        if any(i is None for i in idx):
            raise SystemExit(f"official proxy target misses {sum(i is None for i in idx)}/{len(idx)} of this batch's ids")
        idx = torch.as_tensor(idx, device=self.pbar.device)
        return self.pbar[idx], self.beta0[idx]


class Student:
    """One non-softmax student around an (adapted) model. logits_fn(x) -> logits; head_attr names the classifier
    module (the L-EDD log-variance head wraps it); targets_fn(question_ids) -> the teacher's mean predictive.
    teacher_file None: a student for outputs() only (no fit target is read; loss() then fails)."""

    def __init__(self, kind: str, model: nn.Module, logits_fn, head_attr: str, n_classes: int, targets_fn,
            teacher_file: str | None, teacher_key: str, device):
        if kind not in STUDENTS:
            raise SystemExit(f"Student is for {' / '.join(STUDENTS)}, not {kind!r}")
        self.kind, self.targets_fn = kind, targets_fn
        # gauss_ledd_norm: the student's mean lives in the teacher's normalised space, mu = log_softmax(z)
        # (shift-invariant, so its predictive is unchanged)
        self.logits_fn = (lambda x: F.log_softmax(logits_fn(x), -1)) if kind == "gauss_ledd_norm" else logits_fn
        self.gen = torch.Generator(device=device)
        self.noise = "cuda"   # "counter" (set by cvp.pipeline): the seeded evaluation draws from counter_rng (any GPU)
        self.counter, self.row = None, 0
        self.head_params = []
        if kind == "gauss_ledd_norm":
            base = getattr(model, head_attr)
            lin = base if isinstance(base, nn.Linear) else base.base   # LoRALinear keeps the frozen linear as .base
            self.head = LogitStdHead(base, lin.in_features, n_classes, log_var=True)
            setattr(model, head_attr, self.head)
            self.head_params = list(self.head.student_std.parameters())
            print(f"  {kind} student: log-variance head {sum(p.numel() for p in self.head_params):,} parameters (init "
                f"log-var {GAUSS_NLL_LOGVAR0:g}), 0 fit / {EVAL_DRAWS} eval draws", flush=True)
            if teacher_file is not None:
                self.moments = TeacherLogitMoments(teacher_file, teacher_key, device)
        else:
            if teacher_file is not None:
                self.official = ProxyOfficial(teacher_file, device)
            print("  dirichlet_official student: alpha = exp(z) + 1, normalised reverse KL (official), predictive softmax(z)",
                flush=True)

    def reset(self) -> None:
        """Restart the evaluation noise: call before every evaluation / holdout pass."""
        self.gen.manual_seed(EVAL_SEED)
        self.counter, self.row = CounterStream(EVAL_SEED, STREAMS["student"]), 0

    def _draws(self, mu: torch.Tensor, n: int, gen, row0: int | None = None) -> torch.Tensor:
        """Softmax draws [n, B, K]; noise "counter": the stream's next numbers, or with row0 the draws of rows row0..
        by their index (rows_normal)."""
        if self.noise == "cuda":
            eps = torch.randn((n, *mu.shape), device=mu.device, dtype=mu.dtype, generator=gen)
        elif gen is None or self.counter is None:
            raise RuntimeError("noise 'counter' covers the seeded evaluation draws only, after reset()")
        elif row0 is not None:
            eps = rows_normal(row0, len(mu), 0, n, mu.shape[-1], n, EVAL_SEED, stream=STREAMS["student"],
                device=mu.device, dtype=mu.dtype)
        else:
            eps = self.counter.normal((n, *mu.shape), mu.device, mu.dtype)
        return F.softmax(mu + self.head.std * eps, -1)

    def loss(self, x: torch.Tensor, question_ids: torch.Tensor, training: bool) -> torch.Tensor:
        """Per-example fit objective. gauss_ledd_norm: the CE to the teacher mean plus LEDD_BETA x the Gaussian KL to
        the teacher's logit moments (closed form, no draws); dirichlet_official: the official normalised reverse KL."""
        z = self.logits_fn(x)
        if self.kind == "gauss_ledd_norm":   # KL[N(m, v) || N(mu, e^s)]: the NLL minus a constant
            m, v = self.moments(question_ids)
            s = self.head.logvar.float()
            nll = 0.5 * (s - v.log() + (v + (m - z.float()) ** 2) * (-s).exp() - 1).sum(-1)
            ce = -(self.targets_fn(question_ids) * F.log_softmax(z.float(), -1)).sum(-1)
            return ce + LEDD_BETA * nll
        pbar, beta0 = self.official(question_ids)   # rkl_proxy_loss: target-weighted log-likelihood + entropy / (beta0 + K)
        alpha = z.double().exp() + 1
        a0 = alpha.sum(-1, keepdim=True)
        dg = torch.digamma(alpha) - torch.digamma(a0)
        ent = torch.lgamma(alpha).sum(-1) - torch.lgamma(a0[:, 0]) - ((alpha - 1) * dg).sum(-1)
        return (-(pbar * dg).sum(-1) - ent / (beta0 + alpha.shape[-1])).float()

    @torch.no_grad()
    def outputs(self, x: torch.Tensor) -> dict:
        """{probs [B, K] float32, mi [B], plus logit_mean / logit_var / probs_det (L-EDD) or alpha (Proxy-EnD2)}."""
        z = self.logits_fn(x)
        if self.kind == "gauss_ledd_norm":
            p = self._draws(z, EVAL_DRAWS, self.gen, self.row)
            self.row += len(z)
            mean = p.mean(0)
            return {"probs": mean.float(), "mi": (entropy(mean) - entropy(p).mean(0)).float(),
                "logit_mean": z.float(), "logit_var": self.head.std.float() ** 2,
                "probs_det": F.softmax(z.float(), -1)}
        alpha = z.double().exp() + 1
        return {"probs": F.softmax(z.float(), -1), "mi": dirichlet_mi(alpha).float(), "alpha": alpha.float()}


DRAW_CHUNK = 100   # SigmoidLEDD's evaluation draws per chunk: [chunk, B, 3129] floats at a time; 50 / 100 / 250


def bernoulli_entropy(p: torch.Tensor) -> torch.Tensor:
    """Entropy of the independent-Bernoulli answer vector, summed over answers (the teacher captures' definition)."""
    p = p.float().clamp(1e-7, 1 - 1e-7)
    return -(p * p.log() + (1 - p) * (1 - p).log()).sum(-1)


class RawLogitMoments:
    """The teacher's per-answer mean m and variance v [N, K] (float32, on device) of the RAW logits over its draws, looked
    up BY ID from the same comma-separated files the spec's teacher reads (--logit_moments captures)."""

    def __init__(self, teacher_file: str, teacher_key: str, device):
        if teacher_key != "probs":
            raise SystemExit(f"gauss_ledd: the logit moments cover the capture's full draw budget, not {teacher_key!r}")
        rows, ms, vs = {}, [], []
        for path in teacher_file.split(","):
            z = np.load(path)
            if "logit_mean" not in z.files or str(z["logit_normalisation"]) != "none":
                raise SystemExit(f"gauss_ledd: {path} has no raw-logit moments (it holds {sorted(z.files)}); "
                    "recapture the teacher with --logit_moments")
            off = sum(len(m) for m in ms)
            rows.update({int(q): off + i for i, q in enumerate(z["question_id"])})
            ms.append(torch.as_tensor(z["logit_mean"])); vs.append(torch.as_tensor(z["logit_var"]))
        self.rows, self.m, self.v = rows, torch.cat(ms).to(device), torch.cat(vs).to(device)
        if not (self.v > 0).all():
            raise SystemExit(f"gauss_ledd: {int((self.v <= 0).sum())} teacher logit variances are 0 — ln v is undefined")
        q = np.percentile(self.v.sqrt().cpu().numpy(), [1, 50, 99])
        print(f"  teacher raw-logit moments: {len(rows)} rows, logit std p1 / p50 / p99 = {q[0]:.3g} / {q[1]:.3g} / "
            f"{q[2]:.3g}", flush=True)

    def __call__(self, question_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = [self.rows.get(int(q)) for q in question_ids.tolist()]
        if any(i is None for i in idx):
            raise SystemExit(f"teacher logit moments miss {sum(i is None for i in idx)}/{len(idx)} of this batch's ids")
        idx = torch.as_tensor(idx, device=self.m.device)
        return self.m[idx], self.v[idx]


class SigmoidLEDD:
    """Student's interface (loss / outputs / reset / head_params) for gauss_ledd on a sigmoid head.
    logits_fn(x) -> raw answer logits; head_attr names the answer classifier inside `model` (wrapped by the head).
    teacher_file None: a student for outputs() only (no logit moments are read)."""

    def __init__(self, model: nn.Module, logits_fn, head_attr: str, n_answers: int, targets_fn,
            teacher_file: str | None, teacher_key: str, device):
        self.kind, self.logits_fn, self.targets_fn = "gauss_ledd", logits_fn, targets_fn
        base = getattr(model, head_attr)
        lin = base if isinstance(base, nn.Linear) else base.base   # LoRALinear keeps the frozen linear as .base
        self.head = LogitStdHead(base, lin.in_features, n_answers, log_var=True)
        setattr(model, head_attr, self.head)
        self.head_params = list(self.head.student_std.parameters())
        if teacher_file is not None:
            self.moments = RawLogitMoments(teacher_file, teacher_key, device)
        self.gen = torch.Generator(device=device)
        self.noise, self.row = "cuda", 0   # noise "counter" (set by cvp.pipeline): each row's draws by its index
        print(f"  gauss_ledd (sigmoid) student: log-variance head {sum(p.numel() for p in self.head_params):,} "
            f"parameters, 0 fit / {EVAL_DRAWS} eval draws, beta {LEDD_BETA:g}", flush=True)

    def reset(self) -> None:
        """Restart the evaluation noise: call before every evaluation / holdout pass."""
        self.gen.manual_seed(EVAL_SEED)
        self.row = 0

    def loss(self, x, question_ids: torch.Tensor, training: bool) -> torch.Tensor:
        """Per-example L-EDD objective: summed BCE of sigmoid(mu) to the teacher mean + LEDD_BETA x the per-answer
        Gaussian KL[N(m, v) || N(mu, e^s)] (closed form, no draws; `training` is unused)."""
        z = self.logits_fn(x).float()
        m, v = self.moments(question_ids)
        s = self.head.logvar.float()
        nll = 0.5 * (s - v.log() + (v + (m - z) ** 2) * (-s).exp() - 1).sum(-1)
        ce = F.binary_cross_entropy_with_logits(z, self.targets_fn(question_ids).float(), reduction="none").sum(-1)
        return ce + LEDD_BETA * nll

    @torch.no_grad()
    def outputs(self, x) -> dict:
        """{probs [B, K] (sampled), mi [B], probs_det [B, K] = sigmoid(mu), logit_mean [B, K] = mu, logit_var [B, K]},
        float32 (logit_mean: the energy distance of a stored student needs the Gaussian's mean)."""
        z = self.logits_fn(x).float()
        std = self.head.std.float()
        acc, hacc = torch.zeros_like(z), torch.zeros(z.shape[0], device=z.device)
        for start in range(0, EVAL_DRAWS, DRAW_CHUNK):
            k = min(DRAW_CHUNK, EVAL_DRAWS - start)
            eps = torch.randn((k, *z.shape), device=z.device, dtype=z.dtype, generator=self.gen) \
                if self.noise == "cuda" else rows_normal(self.row, len(z), start, k, z.shape[-1], EVAL_DRAWS,
                EVAL_SEED, stream=STREAMS["student"], device=z.device, dtype=z.dtype)
            p = torch.sigmoid(z + std * eps)
            acc += p.sum(0)
            hacc += bernoulli_entropy(p).sum(0)
        mean = acc / EVAL_DRAWS
        self.row += len(z)
        return {"probs": mean, "mi": bernoulli_entropy(mean) - hacc / EVAL_DRAWS, "probs_det": torch.sigmoid(z),
            "logit_mean": z, "logit_var": std ** 2}


class LoRALinear(nn.Module):
    """Frozen base linear plus a trainable low-rank update; B starts at zero."""

    def __init__(self, base: nn.Linear, rank: int, scaling: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(base.weight.device, base.weight.dtype)
        self.lora_B.to(base.weight.device, base.weight.dtype)
        self.scaling = scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))


class LoRAConv2d(nn.Module):
    """Frozen base convolution plus a rank-r bottleneck: y = W*x + s * B(A(x)).

    A keeps the base layer's kernel, stride, padding and dilation, so it alone fixes the output
    geometry and B is a 1x1 mixer that can start at zero — the adapted model is bit-identical to
    the mean network before the first step.
    """

    def __init__(self, base: nn.Conv2d, rank: int, scaling: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        r = min(rank, base.out_channels)
        self.lora_A = nn.Conv2d(base.in_channels, r, base.kernel_size, stride=base.stride,
            padding=base.padding, dilation=base.dilation, groups=base.groups, bias=False)
        self.lora_B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(base.weight.device, base.weight.dtype)
        self.lora_B.to(base.weight.device, base.weight.dtype)
        self.scaling = scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))


def inject_lora(model: nn.Module, patterns: tuple, rank: int, scaling: float) -> list:
    """Adapt every Conv2d / Linear whose path contains one of `patterns`; returns the adapters."""
    targets = [(n, m) for n, m in model.named_modules()
        if isinstance(m, (nn.Conv2d, nn.Linear)) and any(p in n for p in patterns)]
    if not targets:
        raise SystemExit(f"no conv or linear matches {patterns}")
    for name, mod in targets:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        wrapper = LoRAConv2d if isinstance(mod, nn.Conv2d) else LoRALinear
        setattr(parent, name.rsplit(".", 1)[-1], wrapper(mod, rank, scaling))
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for n, p in model.named_parameters() if ".lora_" in n]
    for p in params:
        p.requires_grad_(True)
    n_conv = sum(1 for _, m in targets if isinstance(m, nn.Conv2d))
    print(f"  LoRA on {len(targets)} modules ({n_conv} conv, {len(targets) - n_conv} linear), "
        f"rank {rank}, scaling {scaling:g}: {sum(p.numel() for p in params) / 1e6:.2f} M trainable "
        f"of {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)
    return params


def load_student_state(method: str, net, state: dict, dev) -> None:
    """Write a fitted student state (fitting.student_state) into its LoRA / head modules; every one must be in it."""
    res = net.load_state_dict({k: v.to(dev) for k, v in state.items()}, strict=False)
    missing = [k for k in res.missing_keys if ".lora_" in k or ".student_" in k]
    if res.unexpected_keys or missing:
        raise RuntimeError(f"{method}: unexpected {res.unexpected_keys[:3]}, missing {missing[:3]}")
