"""Full activation-covariance propagation through the UCI MLPs: Streamlining as in their paper, and CVP's exact rule.

Streamlining (Li et al., ICLR 2025, Sec. 3.1, Eqs. 3-6) propagates the FULL covariance of the activations through an
MLP; eval_uci.py's streamlining* / cvp* methods carry only the diagonal. With a deterministic input and a diagonal weight
posterior the first hidden layer's pre-activations are independent, so the two coincide for one hidden layer and differ
only on the two-hidden-layer sets (PT, CCPP).

    linear   Sigma_out = W Sigma_in W^T + diag(w_var @ (diag Sigma_in + mu^2)) + diag(b_var)   (LinearCovMixin, exact)
    delta    Streamlining's ReLU: mean relu(m), cov J Sigma J with J = 1[m > 0]              (ActivationCovMixin._delta_cov)
    exact    CVP's ReLU: the exact first and second moments of relu(h), h ~ N(m, Sigma): the univariate closed form on
                the diagonal, the truncated bivariate-normal moments (Rosenbaum 1961) off it, with the bivariate normal
                CDF by Genz's BVNU (Drezner-Wesolowsky / Genz 2004, 20-point Gauss-Legendre), all in float64

The per-channel tau of a CVPMLP is ignored (T = 1). Methods (validate + test), added by eval_uci.run_fold when the net
has more than one hidden layer, or by this script to existing results:

    streamlining_k1_fullcov     Streamlining exactly as in their paper: full covariance, Delta ReLU, no scale
    streamlining_val_fullcov    + their labelled validation scale on v_f (calib_uci.labelled_scale, as
                                    streamlining_val)
    cvp_k1_fullcov              CVP's exact ReLU moments with the full covariance, T = 1

Run alone, it adds only these methods to finished eval_uci.py results of SETS: it re-draws the fold's MC teacher on the
validation / test inputs with eval_uci's seed (the test draws must equal test_samples/mc.npz bit for bit), re-derives
the noise sigma as eval_uci does (must equal the stored one), and merges the new methods into runs_metrics.json,
calibration.json and names.UCI_PREDICTIONS; every existing entry keeps its values, under its current name
(names.UCI).

    uv run experiments/uci/fullcov_uci.py
    uv run experiments/uci/fullcov_uci.py --sets pt --regime learned --folds 0     # optional narrowing
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from calib_uci import labelled_scale
from mlp_cvp import CVPMLP, ivon_variances
from uci_data import N_FOLDS, NOISE_PROTOCOL, REGIMES, fold_split, tag
from uci_metrics import gaussian_metrics, tune_sigma2

from cvp.evaluation import names, results_layout as RL
from cvp.models.cvp.covariance import ActivationCovMixin, CovPair, LinearCovMixin
from cvp.sampling import FlatSampler

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

SETS    = ("pt", "ccpp")              # the two-hidden-layer sets; --sets narrows
FOLDS   = tuple(range(N_FOLDS))
CHUNK   = 256                         # inputs per propagation chunk (memory: CHUNK x H^2 x 20 nodes x 8 B)
RHO_MAX = 1 - 1e-10                  # off-diagonal correlations clamped to +-RHO_MAX (keeps sqrt(1 - rho^2) > 0)

# ══════════════════════════════════════════════════════════════════════════════

METHODS = ("streamlining_k1_fullcov", "streamlining_val_fullcov", "cvp_k1_fullcov")
_GL_X, _GL_W = (torch.from_numpy(a) for a in np.polynomial.legendre.leggauss(20))
_SQRT2PI = math.sqrt(2 * math.pi)


def _phi(x):
    return torch.exp(-0.5 * x * x) / _SQRT2PI


def bvn_upper(h, k, r):
    """P(X > h, Y > k) for a standard bivariate normal with correlation r (|r| < 1), elementwise (Genz's BVNU)."""
    Phi = torch.special.ndtr
    t = (1 + _GL_X).to(h)                                     # Gauss-Legendre nodes on [0, 2]
    w = _GL_W.to(h)
    hk = h * k
    # |r| < 0.925: Plackett's integral over asin(r), Drezner-Wesolowsky substitution
    ra = r.clamp(-0.925, 0.925)
    asr = torch.asin(ra) / 2
    sn = torch.sin(asr[..., None] * t)
    small = (torch.exp((sn * hk[..., None] - ((h * h + k * k) / 2)[..., None]) / (1 - sn * sn)) * w).sum(-1)
    small = small * asr / (2 * math.pi) + Phi(-h) * Phi(-k)
    # |r| >= 0.925: Genz's expansion around |r| = 1 (k -> -k for r < 0)
    neg = r < 0
    kb = torch.where(neg, -k, k)
    hkb = torch.where(neg, -hk, hk)
    as_ = (1 - r * r).clamp(min=1e-300)
    a = as_.sqrt()
    bs = (h - kb) ** 2
    c = (4 - hkb) / 8
    d = (12 - hkb) / 80
    big = a * torch.exp(-(bs / as_ + hkb) / 2) * (1 - c * (bs - as_) * (1 - d * bs) / 3 + c * d * as_ * as_)
    b = bs.sqrt()
    tail = torch.exp(-hkb / 2) * _SQRT2PI * Phi(-b / a) * b * (1 - c * bs * (1 - d * bs) / 3)
    big = big - torch.where(hkb > -100, tail, torch.zeros_like(tail))
    xs = (a[..., None] / 2 * t) ** 2
    rs = (1 - xs).sqrt()
    sp = 1 + c[..., None] * xs * (1 + 5 * d[..., None] * xs)
    ep = torch.exp(-(hkb[..., None] / 2) * xs / (1 + rs) ** 2) / rs
    quad = (torch.exp(-(bs[..., None] / xs + hkb[..., None]) / 2) * (sp - ep) * w).sum(-1)
    big = (a / 2 * quad - big) / (2 * math.pi)
    lo = torch.where(h < 0, Phi(kb) - Phi(h), Phi(-h) - Phi(-kb))
    big = torch.where(~neg, big + Phi(-torch.maximum(h, kb)), torch.where(h >= kb, -big, lo - big))
    return torch.where(r.abs() < 0.925, small, big).clamp(0, 1)


def relu_moments_full(m, cov):
    """Exact mean [B, H] and covariance [B, H, H] of relu(h), h ~ N(m, cov), in float64."""
    Phi = torch.special.ndtr
    v = torch.diagonal(cov, dim1=-2, dim2=-1)
    s = v.sqrt()
    al = m / s
    mu = m * Phi(al) + s * _phi(al)
    var = (v * Phi(al) + mu * (m - mu)).clamp(min=0)           # = activations.relu_moments
    rho = (cov / (s[..., :, None] * s[..., None, :])).clamp(-RHO_MAX, RHO_MAX)
    ai, aj = al[..., :, None].expand_as(rho), al[..., None, :].expand_as(rho)
    rr = (1 - rho * rho).sqrt()
    L = bvn_upper(-ai, -aj, rho)                                # P(h_i > 0, h_j > 0)
    gi = Phi((aj - rho * ai) / rr)
    gj = Phi((ai - rho * aj) / rr)
    ez_i = _phi(ai) * gi + rho * _phi(aj) * gj                  # E[z_i 1], z = (h - m) / s, 1 = 1[h_i > 0, h_j > 0]
    ez_j = _phi(aj) * gj + rho * _phi(ai) * gi
    ezz = (rho * L - rho * ai * _phi(ai) * gi - rho * aj * _phi(aj) * gj
        + rr / _SQRT2PI * _phi(((ai * ai - 2 * rho * ai * aj + aj * aj) / (rr * rr)).sqrt()))
    mi, mj = m[..., :, None], m[..., None, :]
    si, sj = s[..., :, None], s[..., None, :]
    e_ij = mi * mj * L + mi * sj * ez_j + mj * si * ez_i + si * sj * ezz
    out = e_ij - mu[..., :, None] * mu[..., None, :]
    return mu, torch.diagonal_scatter(out, var, dim1=-2, dim2=-1)


@torch.no_grad()
def propagate(model: CVPMLP, x: torch.Tensor) -> list[CovPair]:
    """-> the pre-activation CovPair (mean [B, 1, H], cov [B, H, H]) of every linear layer, float64, T = 1."""
    lins = [copy.deepcopy(lin).double() for lin in model.linears]
    x = x.double()
    h = CovPair(mean=x[:, None], cov=x.new_zeros(x.shape[0], x.shape[1], x.shape[1]))
    out = []
    for i, lin in enumerate(lins):
        h = LinearCovMixin.cov_forward(lin, h)
        out.append(h)
        if i < len(model.acts):
            m = h.cls_mean
            if model.rule == "delta":
                m, cov = ActivationCovMixin._delta_cov(model.acts[i], m, h.cov)
            else:
                m, cov = relu_moments_full(m, h.cov)
            h = CovPair(mean=m[:, None], cov=cov)
    return out


def fullcov_predict(model: CVPMLP, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (mu_f, v_f) [B] float32 of the full-covariance propagation."""
    outs = [propagate(model, xc)[-1] for xc in x.split(CHUNK)]
    return (torch.cat([o.cls_mean[:, 0] for o in outs]).float(), torch.cat([o.cov[:, 0, 0] for o in outs]).float())


def fullcov_preds(models: dict, xs: dict, y_val, sigma2: float, calib: dict) -> dict:
    """-> {split: {method: (mu, v_f)}} for the val / test inputs of ``xs``; the labelled scale's fit into ``calib``."""
    pv = {rule: {sp: fullcov_predict(models[rule], xs[sp]) for sp in ("val", "test")} for rule in ("delta", "exact")}
    ln_c, info = labelled_scale(*pv["delta"]["val"], y_val, sigma2)
    calib["streamlining_val_fullcov"] = {"ln_scale": ln_c, **info}
    return {sp: {"streamlining_k1_fullcov": pv["delta"][sp],
            "streamlining_val_fullcov": (pv["delta"][sp][0], pv["delta"][sp][1] * math.exp(ln_c)),
            "cvp_k1_fullcov": pv["exact"][sp]} for sp in ("val", "test")}


def add_fold(name: str, fold: int, regime: str) -> dict:
    """Merge the full-covariance methods into one finished (set, fold, regime); -> the test metrics of the new
    methods."""
    from eval_uci import MC_DRAWS, MC_SEED, draws_on, load  # here, not at the top: eval_uci imports this module
    rtag = tag(name, regime)
    files = {ph: RL.metrics_dir(rtag, fold, ph) / RL.RUNS_METRICS_NAME for ph in ("validate", "test")}
    stored = {ph: names.uci_result(json.loads(p.read_text())) for ph, p in files.items()}
    data = fold_split(name, fold)
    net, opt, sigma2, meta = load(name, fold, regime)
    variances = ivon_variances(net, opt.state_dict())
    models = {"exact": CVPMLP(net, variances, "exact"), "delta": CVPMLP(net, variances, "delta")}
    xs = {k: data[k][0] for k in ("val", "test")}
    torch.manual_seed(MC_SEED + fold)                          # eval_uci's teacher: same seed, same draw order
    sampler = FlatSampler.from_optimizer(opt, torch.device("cpu"))
    D = draws_on(net, sampler, xs, MC_DRAWS)
    sd = RL.samples_dir(rtag, fold, "test")
    with np.load(sd / "mc.npz") as z:
        if not np.array_equal(z["draws"], D["test"].numpy().astype(np.float32)):
            raise RuntimeError(f"{rtag} fold {fold}: re-drawn test draws differ from mc.npz")
    if regime == "learned" and NOISE_PROTOCOL == "val":
        sigma2 = tune_sigma2(data["val"][1], D["val"])[0]
    if math.sqrt(sigma2) != stored["test"]["sigma"]:
        raise RuntimeError(f"{rtag} fold {fold}: sigma {math.sqrt(sigma2)} != stored {stored['test']['sigma']}")
    calib = {}
    preds = fullcov_preds(models, xs, data["val"][1], sigma2, calib)
    y_sd_log = math.log(meta["y_sd"])
    for ph, sp in (("validate", "val"), ("test", "test")):
        mu_s, v_s = D[sp].mean(0), D[sp].var(0)
        for method, (mu, v) in preds[sp].items():
            r = gaussian_metrics(data[sp][1], mu, v, sigma2, mu_s, v_s)
            r["nlpd_orig"] = r["nlpd"] + y_sd_log
            stored[ph]["methods"][method] = r
        files[ph].write_text(json.dumps(stored[ph], indent=1))
    cpath = RL.metrics_dir(rtag, fold, "validate") / "calibration.json"
    c = json.loads(cpath.read_text())
    c["fits"] = names.uci_methods(c["fits"]) | calib
    cpath.write_text(json.dumps(c, indent=1))
    with np.load(sd / names.UCI_PREDICTIONS) as z:
        old = names.uci_predictions({k: z[k] for k in z.files})
    old["methods"] = np.array([a for a in old["methods"] if a not in METHODS] + list(METHODS))
    for method, (mu, v) in preds["test"].items():
        old[f"{method}_mu"], old[f"{method}_v"] = mu.numpy(), v.numpy()
    np.savez(sd / names.UCI_PREDICTIONS, **old)
    return stored["test"]["methods"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--regime", nargs="+", default=list(REGIMES), choices=list(REGIMES))
    ap.add_argument("--folds", nargs="+", type=int, default=list(FOLDS), help="optional: narrow the folds")
    args = ap.parse_args()
    torch.set_num_threads(1)
    total, k, t0 = len(args.regime) * len(args.sets) * len(args.folds), 0, time.time()
    for regime in args.regime:
        for name in args.sets:
            for fold in args.folds:
                test = add_fold(name, fold, regime)
                k += 1
                el = time.time() - t0
                show = " ".join(f"{a} {test[a]['nlpd']:.3f}/{test[a]['kl_f']:.4f}" for a in
                    ("streamlining_k1", "streamlining_k1_fullcov", "streamlining_val", "streamlining_val_fullcov",
                        "cvp_k1", "cvp_k1_fullcov"))
                print(f"[{k}/{total} {100 * k / total:.0f}%] {regime} {name} fold {fold}: NLPD/KL_f {show}  "
                    f"(elapsed {el / 60:.1f} min, ETA {el / k * (total - k) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
