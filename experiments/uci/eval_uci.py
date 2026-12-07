"""Every method of the UCI regression comparison on every (set, fold): MAP, IVON MC, Streamlining, CVP (+ calibration).

Per fold: the checkpoint of ivon-experiments' posteriors/train_ivon_uci.py (IVON posterior + the learned noise sigma,
shared by every method), MC_DRAWS FlatSampler draws on the train / val / test inputs, then the methods (all Gaussian
N(mu, v_f + sigma^2) except the MC ones; names: cvp.evaluation.names.UCI):

    map                       the IVON mean network, v_f = 0
    map_T_val                 replica only: MAP + T, the map method with its noise sigma tuned on the labelled
                                validation NLPD (the learned regime's map method already is this)
    mc<MC_DRAWS>              the MC mixture over MC_DRAWS draws (the teacher)
    mc<MC_DRAWS>_alpha_val    calibrated MC: the posterior sigma tempered by one alpha (FlatSampler.set_alpha) picked
                                on ALPHAS by the labelled validation NLPD (ALPHA_DRAWS common-random-number draws per
                                alpha), then MC_DRAWS fresh draws
    mc64                      the block protocol: mean over MC64_BLOCKS disjoint 64-draw blocks of the same draws
    streamlining_k1           Streamlining: Delta ReLU, no scale
    streamlining_val          Streamlining's own protocol: Delta ReLU + ONE scale on v_f grid-searched by the
                                labelled validation NLPD (sigma^2 added after the scale)
    streamlining              Delta ReLU + one output scale fitted label-free (KL to MC on the training inputs)
    cvp_k1                    CVP: exact ReLU moments, T = 1
    cvp_logit                 CVP + one output scale, label-free
    cvp_prenl_chan            CVP + per-channel variance temperatures, label-free (the main method)
    cvp_prenl_chan_h1         cvp_prenl_chan + an H1 per-input variance head, label-free
    cvp_prenl_chan_obj-ed<lam>  cvp_prenl_chan refitted with KL + lam * energy distance, label-free
    cvp_logit_val             CVP + one output scale by labelled validation NLPD (parity with streamlining_val: only
                                the propagation rule differs)
    cvp_alpha_val             CVP with the weight variances tempered by one alpha (var * alpha^2) picked on ALPHAS by
                                the labelled validation NLPD (parity with mc<MC_DRAWS>_alpha_val: the same knob)
    streamlining_k1_fullcov   two hidden layers only (PT, CCPP; fullcov_uci.py): Streamlining as in their paper, the
                                full activation covariance with the Delta ReLU; streamlining_val_fullcov = + their
                                val scale
    cvp_k1_fullcov            two hidden layers only: CVP's exact ReLU moments with the full activation covariance,
                                T = 1

Two regimes (uci_data.REGIMES): learned (learned shared sigma, tempered ess) and replica (sigma = 1, ess = N).

Label-free fit lrs: FIT_LRS on fold 0 (holdout loss picks one per method, written to
seed0/validate_metrics/fit_lr.json), reused on folds 1..4 (the lr protocol).

Writes, per (set, fold), with results_layout: <phase>_metrics/runs_metrics.json (every method, phase validate / test),
validate_metrics/calibration.json (fits: lr, steps, fitted tau, scales), test_samples/mc.npz (test draws float32 +
train-pool teacher moments), test_samples/<names.UCI_PREDICTIONS> (per-method test mu, v_f).

    uv run experiments/uci/eval_uci.py
    uv run experiments/uci/eval_uci.py --sets servo ccs     # optional narrowing
"""
import argparse
import json
import math
import time

import ivon
import numpy as np
import torch
from calib_uci import H1, fit, labelled_scale, predict
from fullcov_uci import fullcov_preds
from la_uci import LaplaceMLP, jacobian, summary
from mlp_cvp import CVPMLP, ivon_variances, make_mlp
from uci_data import DATASETS, N_FOLDS, NOISE_PROTOCOL, REGIMES, ckpt_path, fold_split, map_path, tag
from uci_metrics import gauss_nll, gaussian_metrics, mixture_metrics, mixture_nlpd, tune_sigma2

from cvp.evaluation import names, results_layout as RL
from cvp.sampling import FlatSampler

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

SETS         = tuple(DATASETS)           # --sets narrows
FOLDS        = tuple(range(N_FOLDS))     # fold 0 first: it picks the fit lrs
MC_DRAWS     = 8000                      # final MC budget (Streamlining: 1000); val NLPD is saturated at 1000
                                            # (<= 0.004 nats of 8000), test on ITT / servo is not
MC64_BLOCKS  = 8                         # disjoint 64-draw blocks (block protocol)
ED_DRAWS     = 128                       # teacher draws stored for the energy-distance term
ED_LAMBDAS   = (0.1, 1.0)                # spread-term weights of the cvp_prenl_chan_obj-ed<lam> methods
FIT_LRS      = (1e-2, 3e-2, 1e-1)        # label-free fit lr grid (fold 0)
MC_SEED      = 777                       # FlatSampler draw seed (per fold: MC_SEED + fold)
ALPHAS       = torch.logspace(-2, math.log10(3.0), 61).tolist()   # posterior temperature grid, 0.01 .. 3
ALPHA_DRAWS  = 1000                      # MC draws per alpha in the validation search (256: within ~0.004 nats)
LAPLACE      = True                      # phase-2 Laplace methods (learned regime; needs checkpoints/uci/<set>/map_fold<k>.pt)

# ══════════════════════════════════════════════════════════════════════════════


def load(name: str, fold: int, regime: str):
    ck = torch.load(ckpt_path(name, fold, regime), weights_only=False)
    m = ck["meta"]
    net = make_mlp(m["d"], tuple(m["hidden"]))
    net.load_state_dict(ck["model"])
    opt = ivon.IVON(net.parameters(), lr=m["recipe"]["lr"], ess=m["ess"], hess_init=m["recipe"]["h0"],
                    weight_decay=m["recipe"]["wd"])
    opt.load_state_dict(ck["optimizer"])
    return net, opt, float(torch.exp(2 * ck["log_sigma"])), m


@torch.no_grad()
def draws_on(net, sampler, xs: dict, S: int) -> dict:
    out = {k: torch.empty(S, x.shape[0]) for k, x in xs.items()}
    for s in range(S):
        with sampler.draw():
            for k, x in xs.items():
                out[k][s] = net(x)[:, 0]
    return out


def run_laplace(name: str, fold: int, data: dict, xs: dict, calib: dict) -> dict:
    """Phase-2 Laplace methods on the AdamW MAP net: -> {split: {method: metrics}}; fit info into ``calib``."""
    ck = torch.load(map_path(name, fold), weights_only=False)
    net = make_mlp(ck["meta"]["d"], tuple(ck["meta"]["hidden"]))
    net.load_state_dict(ck["model"])
    s2 = float(torch.exp(2 * ck["log_sigma"]))
    la = LaplaceMLP(net, s2, xs["train"])
    calib["laplace"] = {**summary(la), **la.tune(xs["val"], data["val"][1])}
    splits = ("val", "test")
    out = {sp: {} for sp in splits}
    all_draws = {kind: la.mc_draws(kind, {sp: xs[sp] for sp in splits}, MC_DRAWS, seed=MC_SEED + 3000 + fold)
        for kind in ("diag", "full")}
    s2_fit = s2
    if NOISE_PROTOCOL in ("val", "max"):   # protocol 1 on the Laplace posterior: sigma from its full-covariance MC
        s2, edge = tune_sigma2(data["val"][1], all_draws["full"]["val"])
        calib["laplace"]["sigma"] = {"train": math.sqrt(s2_fit), "val_tuned": math.sqrt(s2), "edge": edge}
    with torch.no_grad():
        mu_map = {sp: net(xs[sp])[:, 0] for sp in splits}
    s2_map = tune_sigma2(data["val"][1], mu_map["val"][None])[0] if NOISE_PROTOCOL in ("val", "max") else s2
    if NOISE_PROTOCOL == "max":            # the larger of the validation-tuned and the trained sigma
        s2, s2_map = max(s2, s2_fit), max(s2_map, s2_fit)
    calib["laplace"]["sigma_map"] = math.sqrt(s2_map)
    for sp in splits:
        out[sp]["la_map"] = gaussian_metrics(data[sp][1], mu_map[sp], torch.zeros_like(mu_map[sp]), s2_map)
    J = {sp: jacobian(net, xs[sp]) for sp in splits}
    for kind in ("diag", "full"):
        draws = all_draws[kind]
        mom = {sp: (d.mean(0), d.var(0)) for sp, d in draws.items()}
        variances = la.split(la.marginal_var(kind))
        models = {"cvp": CVPMLP(net, variances, "exact"), "streamlining": CVPMLP(net, variances, "delta")}
        scaled = {"cvp": "cvp_logit", "streamlining": "streamlining"}   # the method with one output scale
        method_pred = {sp: {f"la_{kind}_glm": (mu_map[sp], la.glm_var(kind, J[sp]).float())} for sp in splits}
        for rule, model in models.items():
            for p in model.tau:
                p.requires_grad_(False)
            with torch.no_grad():
                pv = {sp: model(xs[sp]) for sp in splits}
            ln_c, info = labelled_scale(*pv["val"], data["val"][1], s2)
            calib[f"la_{kind}_{scaled[rule]}_val"] = {"ln_scale": ln_c, **info}
            for sp in splits:
                method_pred[sp][f"la_{kind}_{rule}_k1"] = pv[sp]
                method_pred[sp][f"la_{kind}_{scaled[rule]}_val"] = (pv[sp][0], pv[sp][1] * math.exp(ln_c))
        for sp in splits:
            y = data[sp][1]
            for method, (mu, v) in method_pred[sp].items():
                out[sp][method] = gaussian_metrics(y, mu, v, s2, *mom[sp])
            out[sp][f"la_{kind}_mc{MC_DRAWS}"] = mixture_metrics(y, draws[sp], s2)
    return out


def lr_file(name, regime):
    return RL.metrics_dir(tag(name, regime), 0, "validate") / "fit_lr.json"


def run_fold(name: str, fold: int, fit_lrs: dict | None, regime: str) -> dict:
    data = fold_split(name, fold)
    net, opt, sigma2, meta = load(name, fold, regime)
    variances = ivon_variances(net, opt.state_dict())
    models = {"exact": CVPMLP(net, variances, "exact"), "delta": CVPMLP(net, variances, "delta")}
    torch.manual_seed(MC_SEED + fold)
    sampler = FlatSampler.from_optimizer(opt, torch.device("cpu"))
    xs = {k: data[k][0] for k in ("train", "val", "test")}
    D = draws_on(net, sampler, xs, MC_DRAWS)
    sigma2_train = sigma2
    sigma2_map = sigma2
    if regime == "learned" and NOISE_PROTOCOL in ("val", "max"):   # protocol 1: one sigma, from the MC validation NLPD
        sigma2, sigma_edge = tune_sigma2(data["val"][1], D["val"])
        with torch.no_grad():                                # MAP: its own validation-tuned sigma
            sigma2_map = tune_sigma2(data["val"][1], net(xs["val"])[:, 0][None])[0]
        if NOISE_PROTOCOL == "max":   # the larger of the validation-tuned and the trained sigma: the trained one is too
            # small when the net overfits its residuals, the tuned one when the few validation points hold no outlier
            sigma2, sigma2_map = max(sigma2, sigma2_train), max(sigma2_map, sigma2_train)
    if regime == "replica":                                  # MAP + T: MAP's noise sigma tuned on validation
        with torch.no_grad():
            sigma2_map_val, map_val_edge = tune_sigma2(data["val"][1], net(xs["val"])[:, 0][None])
    teach = {k: (d.mean(0), d.var(0)) for k, d in D.items()}
    x_pool, (mu_t, v_t) = xs["train"], teach["train"]
    ed_draws = D["train"][:ED_DRAWS]

    preds, calib, picked = {k: {} for k in ("val", "test")}, {}, {}
    y_val = data["val"][1]
    # calibrated MC: one posterior temperature alpha by the labelled validation NLPD
    search = []
    for a in ALPHAS:
        sampler.set_alpha(a)
        torch.manual_seed(MC_SEED + 1000 + fold)
        search.append(mixture_nlpd(y_val, draws_on(net, sampler, {"val": xs["val"]}, ALPHA_DRAWS)["val"], sigma2))
    i_mc = int(np.argmin(search))
    sampler.set_alpha(ALPHAS[i_mc])
    torch.manual_seed(MC_SEED + 2000 + fold)
    D_alpha = draws_on(net, sampler, {k: xs[k] for k in ("val", "test")}, MC_DRAWS)
    sampler.set_alpha(1.0)
    calib[f"mc{MC_DRAWS}_alpha_val"] = {"alpha": ALPHAS[i_mc], "val_nlpd_search": search[i_mc],
                            "val_nlpd_search_at_1": search[int(np.argmin([abs(a - 1) for a in ALPHAS]))],
                            "grid_edge": i_mc in (0, len(ALPHAS) - 1)}

    def put(method, model, head=None, scale=0.0):
        for split in preds:
            with torch.no_grad():
                mu, v = predict(model, xs[split], head)
            preds[split][method] = (mu, v * math.exp(scale))

    with torch.no_grad():
        for split in preds:
            preds[split]["map"] = (net(xs[split])[:, 0], torch.zeros(xs[split].shape[0]))

    def lf_fit(method, model, params, head=None, lam=0.0):
        """Label-free fit of ``params``; fold 0 runs FIT_LRS and keeps the holdout-best, later folds reuse it."""
        start = [p.detach().clone() for p in params]
        lrs = FIT_LRS if fit_lrs is None else (fit_lrs[method],)
        best = None
        for lr in lrs:
            with torch.no_grad():
                for p, s in zip(params, start):
                    p.copy_(s)
            info = fit(model, params, x_pool, mu_t, v_t, lr, seed=fold, head=head, lam=lam,
                        draws=ed_draws if lam else None)
            if best is None or info["holdout_best"] < best[0]["holdout_best"]:
                best = (info, [p.detach().clone() for p in params])
        with torch.no_grad():
            for p, b in zip(params, best[1]):
                p.copy_(b)
        picked[method] = best[0]["lr"]
        calib[method] = {**best[0], "lrs_tried": list(lrs)}

    ex, de = models["exact"], models["delta"]
    for p in (*ex.tau, *de.tau):
        p.requires_grad_(False)
    put("streamlining_k1", de)
    put("cvp_k1", ex)
    if len(meta["hidden"]) > 1:      # full activation covariance: equal to the diagonal methods with one hidden layer
        for split, methods in fullcov_preds(models, xs, y_val, sigma2, calib).items():
            preds[split].update(methods)
    search = []
    for a in ALPHAS:
        ex.set_alpha(a)
        with torch.no_grad():
            mu, v = predict(ex, xs["val"])
        search.append(gauss_nll(y_val.double(), mu.double(), v.double() + sigma2).mean().item())
    i_cvp = int(np.argmin(search))
    ex.set_alpha(ALPHAS[i_cvp])
    put("cvp_alpha_val", ex)
    ex.set_alpha(1.0)
    calib["cvp_alpha_val"] = {"alpha": ALPHAS[i_cvp], "val_nlpd": search[i_cvp], "grid_edge": i_cvp in (0, len(ALPHAS) - 1)}
    for method, model in (("streamlining_val", de), ("cvp_logit_val", ex)):
        mu, v = predict(model, xs["val"])
        ln_c, info = labelled_scale(mu, v, data["val"][1], sigma2)
        calib[method] = {"ln_scale": ln_c, **info}
        put(method, model, scale=ln_c)
    # scalar methods: only the output tau moves
    for method, model in (("streamlining", de), ("cvp_logit", ex)):
        model.tau[-1].requires_grad_(True)
        lf_fit(method, model, [model.tau[-1]])
        model.tau[-1].requires_grad_(False)
        calib[method]["tau"] = [t.tolist() for t in model.tau]
        put(method, model)
        with torch.no_grad():
            model.tau[-1].zero_()
    # per-channel, then its refits with the spread term, then H1 on top of the plain per-channel stage
    for p in ex.tau:
        p.requires_grad_(True)
    lf_fit("cvp_prenl_chan", ex, list(ex.tau))
    vec_state = [t.detach().clone() for t in ex.tau]
    calib["cvp_prenl_chan"]["tau"] = [t.tolist() for t in vec_state]
    put("cvp_prenl_chan", ex)
    for lam in ED_LAMBDAS:
        method = f"cvp_prenl_chan_obj-ed{lam:g}"
        lf_fit(method, ex, list(ex.tau), lam=lam)
        calib[method]["tau"] = [t.tolist() for t in ex.tau]
        put(method, ex)
        with torch.no_grad():
            for t, s in zip(ex.tau, vec_state):
                t.copy_(s)
    for p in ex.tau:
        p.requires_grad_(False)
    head = H1(2 + len(ex.acts))
    lf_fit("cvp_prenl_chan_h1", ex, list(head.parameters()), head=head)
    put("cvp_prenl_chan_h1", ex, head=head)

    la_rows = run_laplace(name, fold, data, xs, calib) if regime == "learned" and LAPLACE else {}

    y_sd_log = math.log(meta["y_sd"])
    metrics = {}
    for split in preds:
        y = data[split][1]
        mu_s, v_s = teach[split]
        rows = {method: gaussian_metrics(y, mu, v, sigma2_map if method == "map" else sigma2, mu_s, v_s)
            for method, (mu, v) in preds[split].items()}
        if regime == "replica":
            rows["map_T_val"] = gaussian_metrics(y, *preds[split]["map"], sigma2_map_val)
        rows[f"mc{MC_DRAWS}"] = mixture_metrics(y, D[split], sigma2)
        rows[f"mc{MC_DRAWS}_alpha_val"] = mixture_metrics(y, D_alpha[split], sigma2)
        blocks = [mixture_metrics(y, D[split][64 * g:64 * (g + 1)], sigma2) for g in range(MC64_BLOCKS)]
        rows["mc64"] = {k: float(np.mean([b[k] for b in blocks])) for k in blocks[0]}
        rows.update(la_rows.get(split, {}))
        for r in rows.values():
            r["nlpd_orig"] = r["nlpd"] + y_sd_log
        metrics[split] = rows
    rtag = tag(name, regime)
    info = {"set": name, "fold": fold, "regime": regime, "sigma": math.sqrt(sigma2), "sigma_train": math.sqrt(sigma2_train), "sigma_map": math.sqrt(sigma2_map),
            "noise_protocol": NOISE_PROTOCOL if regime == "learned" else "fixed",
            "sigma_edge": sigma_edge if regime == "learned" and NOISE_PROTOCOL in ("val", "max") else None,
            **({"sigma_map_val": math.sqrt(sigma2_map_val), "sigma_map_val_edge": map_val_edge}
                if regime == "replica" else {}),
            "n": {k: int(x.shape[0]) for k, x in xs.items()},
            "mc_draws": MC_DRAWS, "recipe": meta["recipe"]}
    for phase, split in (("validate", "val"), ("test", "test")):
        d = RL.metrics_dir(rtag, fold, phase)
        d.mkdir(parents=True, exist_ok=True)
        (d / RL.RUNS_METRICS_NAME).write_text(json.dumps({**info, "split": split, "methods": metrics[split]}, indent=1))
    (RL.metrics_dir(rtag, fold, "validate") / "calibration.json").write_text(json.dumps({**info, "fits": calib},
                                                                                            indent=1))
    sd = RL.samples_dir(rtag, fold, "test")
    sd.mkdir(parents=True, exist_ok=True)
    np.savez(sd / "mc.npz", draws=D["test"].numpy().astype(np.float32), idx=data["idx"]["test"],
                pool_mu=mu_t.numpy(), pool_v=v_t.numpy(), sigma=math.sqrt(sigma2))
    np.savez(sd / names.UCI_PREDICTIONS, methods=np.array(list(preds["test"])), idx=data["idx"]["test"],
                **{f"{a}_mu": m.numpy() for a, (m, _) in preds["test"].items()},
                **{f"{a}_v": v.numpy() for a, (_, v) in preds["test"].items()})
    return picked, metrics["test"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(DATASETS))
    ap.add_argument("--regime", nargs="+", default=list(REGIMES), choices=list(REGIMES))
    ap.add_argument("--folds", nargs="+", type=int, default=list(FOLDS), help="optional: narrow the folds")
    args = ap.parse_args()
    torch.set_num_threads(1)
    total, k, t0 = len(args.regime) * len(args.sets) * len(args.folds), 0, time.time()
    for regime in args.regime:
        for name in args.sets:
            fit_lrs = None
            for fold in args.folds:
                if fold > 0 and fit_lrs is None:
                    fit_lrs = names.uci_methods(json.loads(lr_file(name, regime).read_text()))
                picked, test = run_fold(name, fold, fit_lrs, regime)
                if fold == 0:
                    lr_file(name, regime).write_text(json.dumps(picked, indent=1))
                k += 1
                el = time.time() - t0
                show = " ".join(f"{a} {test[a]['nlpd']:.3f}" for a in ("map", f"mc{MC_DRAWS}",
                    f"mc{MC_DRAWS}_alpha_val", "streamlining_val", "cvp_logit_val", "cvp_prenl_chan"))
                print(f"[{k}/{total} {100 * k / total:.0f}%] {regime} {name} fold {fold}: NLPD {show}  "
                        f"(elapsed {el / 60:.1f} min, ETA {el / k * (total - k) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
