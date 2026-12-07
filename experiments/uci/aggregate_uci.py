"""The UCI regression tables, per regime: every method over the 5 folds, next to Streamlining's Table 1 (MFVI columns).

Reads results/uci_<set>[_replica]/seed<k>/test_metrics/runs_metrics.json (eval_uci.py) and the fold-0 grid
(results/uci_<set>/seed0/validate_metrics/ivon_grid.json, uci_data.pick_winner). A set enters a regime's tables
only when every fold in FOLDS is present (the console says which sets were hidden). Cells are mean +- SEM over folds;
per metric and set, bold = the best method and every method a paired t-test (p >= P_BOLD) cannot tell from it, as in
Streamlining (p = 0.05). The *_fullcov methods (fullcov_uci.py, full activation covariance) exist on PT / CCPP only and
show "-" elsewhere; their bold count runs over those sets. The matched-calibration table adds the paired test of the apples-to-apples pair: CVP and
Streamlining under the SAME labelled scale on the function variance (only the propagation rule differs).

Absolute NLPD of the learned regime is NOT comparable to their Table 1: their per-set noise sigma is undocumented
(sigma = 1 reproduces their AM / REV sampling NLPD only); the replica regime (sigma = 1, ess = N) is the closest match.

    uv run experiments/uci/aggregate_uci.py      # -> outputs/tables/md/uci_regression.md
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from uci_data import DATASETS, N_FOLDS, REGIMES, pick_winner, tag, trials_path, w_n_train

from cvp.evaluation import names as NM, results_layout as RL

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

FOLDS   = tuple(range(N_FOLDS))
OUT     = Path("outputs/tables/md/uci_regression.md")
P_BOLD  = 0.05
METHODS    = ("map", "map_T_val", "mc8000", "mc64", "mc8000_alpha_val", "streamlining_k1", "streamlining_val",
    "streamlining", "cvp_k1", "cvp_logit_val", "cvp_alpha_val", "cvp_logit", "cvp_prenl_chan", "cvp_prenl_chan_h1",
    "cvp_prenl_chan_obj-ed0.1", "cvp_prenl_chan_obj-ed1", "streamlining_k1_fullcov", "streamlining_val_fullcov",
    "cvp_k1_fullcov")   # the method names of cvp.evaluation.names.UCI
MATCHED = ("map", "map_T_val", "mc8000", "mc8000_alpha_val", "streamlining_val", "cvp_logit_val", "cvp_alpha_val",
    "cvp_k1", "cvp_prenl_chan")
PAIR    = ("cvp_logit_val", "streamlining_val")      # the apples-to-apples pair of the matched table
GAP_MC  = ("streamlining_k1", "cvp_k1", "streamlining", "cvp_logit", "cvp_prenl_chan", "cvp_prenl_chan_h1",
    "streamlining_k1_fullcov", "cvp_k1_fullcov")                                            # gap to raw MC-8000
GAP_MCA = ("streamlining_val", "cvp_logit_val", "cvp_alpha_val", "streamlining_val_fullcov")   # gap to MC + val alpha
LA_METHODS = ("la_map", "la_diag_glm", "la_diag_mc8000", "la_diag_streamlining_val", "la_diag_cvp_logit_val",
    "la_diag_cvp_k1", "la_full_glm", "la_full_mc8000", "la_full_streamlining_val", "la_full_cvp_logit_val",
    "la_full_cvp_k1")
LABELS  = {"map": "MAP", "map_T_val": "MAP + val sigma", "mc8000": "MC-8000", "mc64": "MC-64",
    "mc8000_alpha_val": "MC + val alpha",
    "streamlining_k1": "Streaml. T=1", "streamlining_val": "Streaml. + val scale (theirs)",
    "streamlining": "Streaml. distill", "cvp_k1": "CVP T=1", "cvp_logit_val": "CVP + val scale",
    "cvp_alpha_val": "CVP + val alpha", "cvp_logit": "CVP scalar LF", "cvp_prenl_chan": "CVP per-ch LF",
    "cvp_prenl_chan_h1": "CVP per-ch+H1 LF", "cvp_prenl_chan_obj-ed0.1": "CVP ED 0.1 LF",
    "cvp_prenl_chan_obj-ed1": "CVP ED 1 LF", "streamlining_k1_fullcov": "Streaml. full-cov T=1 (PT/CCPP only)",
    "streamlining_val_fullcov": "Streaml. full-cov + val scale (PT/CCPP only)",
    "cvp_k1_fullcov": "CVP full-cov T=1 (PT/CCPP only)", "la_map": "LA MAP", **{f"la_{k}_{a}": f"LA-{k} {b}"
    for k in ("diag", "full") for a, b in (("glm", "GLM"), ("mc8000", "MC"), ("streamlining_val", "Streaml.+val"),
        ("cvp_logit_val", "CVP+val"), ("cvp_k1", "CVP T=1"), ("streamlining_k1", "Streaml. T=1"))}}
METRICS = (("nlpd", "Test NLPD (standardised y)", -1), ("rmse", "Test RMSE (standardised y)", -1),
    ("crps", "Test CRPS", -1), ("cov90", "90 % interval coverage (target 0.90)", 0),
    ("kl_f", "KL(MC-8000 f || method f) on test inputs", -1))
NO_KL   = ("map", "map_T_val", "mc8000", "mc64", "mc8000_alpha_val")
# Streamlining Table 1 (p. 7), MFVI columns: (sampling, ours)
THEIRS  = {"servo": ("1.287 ± 0.069", "1.136 ± 0.182"), "ld": ("1.346 ± 0.280", "1.369 ± 0.440"),
    "am": ("1.004 ± 0.052", "0.807 ± 0.087"), "rev": ("1.076 ± 0.059", "0.925 ± 0.091"),
    "ff": ("2.160 ± 3.003", "2.333 ± 3.671"), "itt": ("0.937 ± 0.047", "0.841 ± 0.065"),
    "ccs": ("0.939 ± 0.068", "0.828 ± 0.108"), "asn": ("0.962 ± 0.054", "0.899 ± 0.065"),
    "cac": ("0.973 ± 0.092", "0.920 ± 0.118"), "pt": ("0.976 ± 0.069", "0.940 ± 0.074"),
    "ccpp": ("0.365 ± 0.040", "0.352 ± 0.042")}
# Streamlining Table 1 (p. 7), Laplace (full covariance) columns: (sampling, GLM, ours)
THEIRS_LA = {"servo": ("3.795 ± 0.110", "1.047 ± 0.172", "1.443 ± 0.077"),
    "ld": ("2.221 ± 0.110", "1.495 ± 0.580", "1.474 ± 0.648"), "am": ("1.812 ± 0.065", "0.492 ± 0.279", "0.478 ± 0.309"),
    "rev": ("1.932 ± 0.045", "0.859 ± 0.129", "0.833 ± 0.156"), "ff": ("2.086 ± 0.292", "1.584 ± 0.950", "1.596 ± 1.217"),
    "itt": ("1.681 ± 0.069", "0.825 ± 0.095", "0.756 ± 0.164"), "ccs": ("1.612 ± 0.048", "0.319 ± 0.109", "0.234 ± 0.161"),
    "asn": ("1.788 ± 0.045", "0.422 ± 0.109", "0.396 ± 0.133"), "cac": ("1.848 ± 0.055", "1.281 ± 0.069", "2.662 ± 1.096"),
    "pt": ("0.984 ± 0.101", "0.576 ± 0.181", "0.651 ± 0.306"), "ccpp": ("1.345 ± 0.085", "-0.062 ± 0.182", "-0.062 ± 0.200")}

# ══════════════════════════════════════════════════════════════════════════════


def load_set(name: str, regime: str):
    rows, sig = [], []
    for k in FOLDS:
        p = RL.metrics_dir(tag(name, regime), k, "test") / RL.RUNS_METRICS_NAME
        if not p.exists():
            return None, None
        d = NM.uci_result(json.loads(p.read_text()))
        rows.append(d["methods"])
        sig.append(d["sigma"])
    return rows, sig


def row(cells):
    return "| " + " | ".join(cells) + " |"


def cell_table(metric, methods, sets, data, sense, extra=None):
    """-> markdown lines; ``extra`` = (headers, {set: cells}) appended as plain columns."""
    head = ["Set"] + [LABELS[a] for a in methods] + (list(extra[0]) if extra else [])
    lines = [row(head), row(["---"] * len(head))]
    wins = {a: 0 for a in methods}
    for name in sets:
        vals = {a: np.array([f[a][metric] for f in data[name]]) for a in methods
            if a in data[name][0] and metric in data[name][0][a]}
        score = {a: (abs(v.mean() - 0.9) if sense == 0 else v.mean()) for a, v in vals.items()}
        best = min(score, key=score.get)
        bold = {best}
        if sense != 0:
            for a, v in vals.items():
                if a != best and (not np.any(v != vals[best]) or ttest_rel(v, vals[best]).pvalue >= P_BOLD):
                    bold.add(a)
        cells = []
        for a in methods:
            if a not in vals:
                cells.append("-")
                continue
            v = vals[a]
            s = f"{v.mean():.3f} ± {v.std(ddof=1) / np.sqrt(len(v)):.3f}"
            cells.append(f"**{s}**" if a in bold else s)
            wins[a] += a in bold
        lines.append(row([name.upper()] + cells + (list(extra[1][name]) if extra else [])))
    lines.append(row(["Bold count"] + [f"{wins[a]}/{sum(a in data[n][0] for n in sets)}" for a in methods]
        + (["-"] * len(extra[0]) if extra else [])))
    return lines


def pair_cells(data, sets, pair=PAIR, names=("CVP", "Streaml."), metric="nlpd"):
    """-> ({set: (mean diff a - b, p, verdict)}, tally) for a pair of methods, paired over folds."""
    out, tally = {}, {names[0]: 0, names[1]: 0, "tie": 0}
    for name in sets:
        a = np.array([f[pair[0]][metric] for f in data[name]])
        b = np.array([f[pair[1]][metric] for f in data[name]])
        p = ttest_rel(a, b).pvalue if np.any(a != b) else 1.0
        verdict = "tie" if p >= P_BOLD else (names[0] if a.mean() < b.mean() else names[1])
        tally[verdict] += 1
        out[name] = (f"{(a - b).mean():+.3f}", f"{p:.3f}", verdict)
    return out, tally


def ms(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) / np.sqrt(len(v)):.3f}"


def gap_table(data, sets, methods, ref, with_kl):
    """-> lines: per set, mean ± SEM over folds of |NLPD(method) - NLPD(ref)| (and the method's KL_f to MC-8000); "-"
    for a method the set lacks."""
    head = ["Set"] + [f"{LABELS[a]} dNLPD" for a in methods] + (
        [f"{LABELS[a]} KL_f" for a in methods] if with_kl else [])
    lines = [row(head), row(["---"] * len(head))]
    for name in sets:
        f = data[name]
        cells = [ms([abs(x[a]["nlpd"] - x[ref]["nlpd"]) for x in f]) if a in f[0] else "-" for a in methods]
        if with_kl:
            cells += [ms([x[a]["kl_f"] for x in f]) if a in f[0] else "-" for a in methods]
        lines.append(row([name.upper()] + cells))
    return lines


def main() -> None:
    md = ["# UCI regression: CVP + calibration vs Streamlining", "",
        ("Generated by `experiments/uci/aggregate_uci.py`. Mean ± SEM over "
        f"{len(FOLDS)} folds; bold = best and every method a paired t-test (p = {P_BOLD}) cannot separate from it "
        "(coverage: closest to 0.90, no test). LF = label-free (fitted to the MC predictive on the training inputs); "
        "val = fitted by NLPD on the labelled validation part (10 % of each training fold, the same for every method). "
        "Regimes: learned = one learned homoscedastic sigma shared by every method, tempered ess from the fold-0 grid; "
        "replica = sigma fixed to 1 on standardised y and ess = N (Streamlining's apparent setting). Their columns "
        "are copied from Streamlining Table 1 (MFVI); their per-set sigma is undocumented, so absolute NLPD is only "
        "roughly comparable, and only in the replica regime."), ""]
    md += ["## Fold-0 IVON sweep winners", "",
        ("One Bayesian sweep per set (fold 0, labelled validation part, objective = MC-64 NLPD minus half the clamped "
            "MC gain over MAP). The replica regime reuses lr / h0 / beta2 with ess = N_train and sigma = 1."), "",
        row(["Set", "lr", "h0", "ess / N", "1 - beta2", "val NLPD MAP", "val NLPD MC-64", "objective",
            "methods with MC < MAP"]), row(["---"] * 9)]
    for name in DATASETS:
        if not trials_path(name).exists() or not trials_path(name).read_text().strip():
            print(f"[{name}] no sweep trials — no winner row")
            continue
        w = pick_winner(name)
        md.append(row([name.upper(), f"{w['lr']:.3g}", f"{w['hess_init']:.3g}", f"{w['ess'] / w_n_train(name):.3g}",
            f"{w['one_minus_beta2']:.3g}",
            f"{w['nlpd_map']:.3f}", f"{w['nlpd_mc']:.3f}", f"{w['objective']:.3f}", f"{w['n_pass']}/{w['n_trials']}"]))
    md.append("")
    for regime in REGIMES:
        data, sigmas = {}, {}
        for name in DATASETS:
            rows, sig = load_set(name, regime)
            if rows is None:
                print(f"[{regime} {name}] missing folds — hidden")
                continue
            data[name], sigmas[name] = rows, sig
            print(f"[{regime} {name}] {len(FOLDS)} fold(s)")
        sets = list(data)
        if not sets:
            continue
        pc, tally = pair_cells(data, sets)
        extra = (("CVP - Streaml.", "p", "better"), pc)
        if regime == "replica":
            extra = (extra[0] + ("theirs MC", "theirs Ours"), {n: pc[n] + THEIRS[n] for n in sets})
        md += [f"## {regime}: test NLPD at matched calibration", "",
            "Noise sd per set (fold mean): " + ", ".join(f"{n.upper()} {np.mean(sigmas[n]):.3f}" for n in sets)
            + f". Paired {LABELS[PAIR[0]]} vs {LABELS[PAIR[1]]}: CVP better on {tally['CVP']}, Streamlining "
            f"on {tally['Streaml.']}, no significant difference on {tally['tie']} of {len(sets)} sets.", ""]
        have = set().union(*(data[n][0] for n in sets))   # map_T_val: replica only; *_fullcov: PT / CCPP only
        md += cell_table("nlpd", [a for a in MATCHED if a in have], sets, data, -1, extra) + [""]
        mc_pc, mc_tally = pair_cells(data, sets, ("mc8000", "map"), ("MC", "MAP"))
        md += [f"## {regime}: does the IVON MC predictive beat MAP? (test NLPD, paired t-test over folds)", "",
            (f"MC better on {mc_tally['MC']}, MAP better on {mc_tally['MAP']}, no significant difference on "
                f"{mc_tally['tie']} of {len(sets)} sets. Sets where MC does not beat MAP are flagged, not hidden."), "",
            row(["Set", "MAP", "MC-8000", "MC - MAP", "p", "better"]), row(["---"] * 6)]
        for name in sets:
            md.append(row([name.upper(), ms([f["map"]["nlpd"] for f in data[name]]),
                ms([f["mc8000"]["nlpd"] for f in data[name]]), *mc_pc[name]]))
        md += ["", f"## {regime}: gap to MC in one pass", "",
            ("dNLPD = abs(NLPD(method) - NLPD(MC-8000)) and KL_f = the function-level KL(MC-8000 to method) on test "
                "inputs, mean ± SEM over folds; uncalibrated (T=1) and label-free (LF, fitted to MC on training "
                "inputs) methods, Streamlining vs CVP. "
                "Full-cov methods (`fullcov_uci.py`) propagate the full activation "
                "covariance, as Streamlining's paper does for MLPs; with one hidden layer it equals the diagonal "
                "propagation, so they exist for the two-hidden-layer sets PT and CCPP only (\"-\" elsewhere)."),
            ""] + gap_table(data, sets, GAP_MC, "mc8000", True)
        md += ["", ("Labelled calibration on the validation part: dNLPD = abs(NLPD(method) - NLPD(MC + val alpha)), "
            "every method with one validation-fitted knob."), ""] + gap_table(data, sets, GAP_MCA, "mc8000_alpha_val",
            False) + [""]
        if regime == "learned" and all("la_map" in data[n][0] for n in sets):
            la_extra = (("theirs LA MC", "theirs GLM", "theirs LA Ours"), {n: THEIRS_LA[n] for n in sets})
            md += ["## learned: Laplace posteriors (AdamW MAP, prior precision by validation GLM NLPD)", "",
                ("KL_f / gaps of these methods refer to their own posterior's MC; the CVP / Streamlining rows "
                    "propagate the posterior's marginal variances (for the full posterior: its diagonal)."), ""]
            md += cell_table("nlpd", LA_METHODS, sets, data, -1, la_extra) + [""]
        for metric, title, sense in METRICS:
            methods = [a for a in METHODS if a in have and not (metric == "kl_f" and a in NO_KL)]
            md += [f"## {regime}: {title}, all methods", ""] + cell_table(metric, methods, sets, data, sense) + [""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(md).rstrip("\n") + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
