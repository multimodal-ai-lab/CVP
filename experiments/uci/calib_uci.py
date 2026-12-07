"""Variance calibration of a CVPMLP: label-free (match the IVON MC predictive) and labelled (Streamlining's scale).

Label-free fits run on the fold's TRAINING inputs (no labels) against the MC teacher's per-input moments (mu_t, v_t)
of f, split FIT_SHARE / rest into fit / holdout; full-batch Adam, holdout check every CHECK_EVERY steps, patience
PATIENCE checks (any improvement resets it), MAX_STEPS cap, best state restored; check 0 = the start point.

    loss = mean_x KL(N(mu_t, v_t) || N(mu_c, v_c)) + lam * ED_rel

ED_rel = the 1-D energy distance between the teacher draws F and the student X ~ N(mu_c, v_c),
2 E|F - X| - E|X - X'| - E|F - F'|, in closed form for the Gaussian side (E|X - X'| = 2 sqrt(v / pi)), divided by the
teacher's within term E|F - F'| + ED_EPS (a per-input constant, U-statistic over the stored draws).

What moves: ``params`` (a list of tensors with requires_grad): the output tau (scalar methods), every tau (per-channel),
or an H1 head. The head ``H1`` maps per-input stats (mu_c, ln v_c, the mean ln v of every hidden layer) through a
zero-initialised MLP to g(x), v' = v_c exp(g).

The labelled method (Streamlining's protocol, their Sec. 4 p. 7 and SUQ ``fit_scale_factor``): one scale on v_f,
grid-searched (their limitation paragraph, p. 10) by the Gaussian NLPD on the labelled validation part, with the noise
sigma^2 added AFTER the scale, not divided by it.
"""
import math

import torch
from torch import nn
from uci_metrics import _abs_mean, gauss_nll, kl_gauss

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

FIT_SHARE   = 0.8          # fit / holdout split of the pool
MAX_STEPS   = 3000         # full-batch Adam steps cap
CHECK_EVERY = 20           # steps between holdout checks
PATIENCE    = 10           # checks without improvement before stopping
ED_EPS      = 1e-8         # added to the teacher within term
HEAD_WIDTH  = 16           # H1 hidden width
SCALE_GRID  = torch.linspace(-8.0, 8.0, 641)   # ln-scale grid of the labelled scale (step 0.025)

# ══════════════════════════════════════════════════════════════════════════════


class H1(nn.Module):
    """Per-input variance scale g(x) on standardised stats; zero last layer, so it starts at the stage it sits on."""

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, HEAD_WIDTH), nn.ReLU(), nn.Linear(HEAD_WIDTH, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.register_buffer("loc", torch.zeros(n_in))
        self.register_buffer("scale", torch.ones(n_in))

    def set_norm(self, s: torch.Tensor) -> None:
        self.loc.copy_(s.mean(0))
        self.scale.copy_(s.std(0))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net((s - self.loc) / self.scale)[:, 0]


def stats(model, x):
    """-> (mu, v, head-input stats [B, 2 + n_hidden_layers])."""
    (mu, v), hidden = model(x, return_hidden=True)
    s = [mu, v.log()] + [h.var.log().mean(1) for h in hidden[:-1]]
    return mu, v, torch.stack(s, 1)


def predict(model, x, head=None):
    mu, v, s = stats(model, x)
    if head is not None:
        v = v * head(s).exp()
    return mu, v


def _within(draws: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    S = draws.shape[0]
    return torch.cat([(c[:, None] - c[None]).abs().sum((0, 1)) / (S * (S - 1)) for c in draws.split(chunk, 1)])


def loss_fn(mu, v, mu_t, v_t, lam, draws=None, within=None):
    loss = kl_gauss(mu_t, v_t, mu, v).mean()
    if lam:
        sd = v.sqrt()
        cross = _abs_mean(draws - mu, sd.expand_as(draws)).mean(0)
        ed = 2 * cross - 2 * sd / math.sqrt(math.pi) - within
        loss = loss + lam * (ed / (within + ED_EPS)).mean()
    return loss


def fit(model, params, x, mu_t, v_t, lr, seed, head=None, lam=0.0, draws=None) -> dict:
    """Fit ``params`` in place on the pool; -> {steps, best_step, holdout loss at start / best}."""
    n = x.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    fi, ho = perm[:int(FIT_SHARE * n)], perm[int(FIT_SHARE * n):]
    within = _within(draws) if lam else None
    if head is not None:
        with torch.no_grad():
            head.set_norm(stats(model, x[fi])[2])

    def batch_loss(idx):
        mu, v = predict(model, x[idx], head)
        return loss_fn(mu, v, mu_t[idx], v_t[idx], lam,
                        draws[:, idx] if lam else None, within[idx] if lam else None)

    opt = torch.optim.Adam(params, lr=lr)
    with torch.no_grad():
        best = start = batch_loss(ho).item()
    best_state, best_step, bad, step = [p.detach().clone() for p in params], 0, 0, 0
    while step < MAX_STEPS and bad < PATIENCE:
        for _ in range(CHECK_EVERY):
            opt.zero_grad()
            batch_loss(fi).backward()
            opt.step()
            step += 1
        with torch.no_grad():
            h = batch_loss(ho).item()
        if not math.isfinite(h):
            raise FloatingPointError(f"non-finite holdout loss at step {step} (lr {lr})")
        if h < best:
            best, best_step, bad = h, step, 0
            best_state = [p.detach().clone() for p in params]
        else:
            bad += 1
    with torch.no_grad():
        for p, b in zip(params, best_state):
            p.copy_(b)
    return {"lr": lr, "steps": step, "best_step": best_step, "holdout_start": start, "holdout_best": best,
            "stopped_by": "cap" if bad < PATIENCE else "patience"}


@torch.no_grad()
def labelled_scale(mu, v_f, y, sigma2) -> tuple[float, dict]:
    """-> (ln c, info): ln c on SCALE_GRID minimising the validation NLPD of N(mu, c v_f + sigma^2)."""
    mu, v_f, y = mu.double(), v_f.double(), y.double()
    nll = torch.stack([gauss_nll(y, mu, t.exp() * v_f + sigma2).mean() for t in SCALE_GRID.double()])
    i = int(nll.argmin())
    edge = i in (0, len(SCALE_GRID) - 1)
    return float(SCALE_GRID[i]), {"val_nlpd": nll[i].item(), "val_nlpd_at_1": nll[len(SCALE_GRID) // 2].item(),
                                    "grid_edge": edge}
