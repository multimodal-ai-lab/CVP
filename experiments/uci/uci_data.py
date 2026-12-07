"""The 11 UCI regression sets of Streamlining (Li et al., ICLR 2025, Table 7), 5-fold splits, standardisation.

Raw tables come from ``ucimlrepo`` (its default feature / target tables reproduce every (n, d) of Table 7) and are
cached once as ``data/uci/<set>.npz`` (float X with NaN for missing, float y, column names). The paper leaves the
encoding open; the choices made here (ENCODING below, recorded in archive/docs_notes/2026-09-28_regression_plan.md):

    servo  motor / screw letters A..E -> ordinal 0..4                                   d = 4
    ld     target "drinks", the 5 blood-test features (selector column not in the table) d = 5
    am     6 missing horsepower values -> training-part mean                           d = 7
    ff     month jan..dec -> 1..12, day mon..sun -> 1..7; target raw burned area       d = 12
    itt    Gender binary, Age bin -> its lower bound, Ethnicity -> alphabetical code; 2 missing Distance -> mean;
            target aveOralF (the first listed target)                                    d = 33
    cac    the 5 non-predictive columns (state, county, community, communityname, fold) DROPPED -> d = 122, not 127
            (communityname is a free-text town name); "?" -> missing -> training-part mean (22 police columns are 84 %
            missing)
    pt     target motor_UPDRS (the first listed target); subject# is not in the feature table  d = 19

Splits: KFold(5, shuffle, random_state=SPLIT_SEED) over the rows; inside each training fold a seeded 10 % holdout is
the labelled validation set of every method; X and y are standardised with the remaining 90 % (the training part).
Missing values are imputed with the training-part mean, i.e. 0 after standardisation.

The checkpoint paths, result tags and sweep winner of ivon-experiments' posteriors/train_ivon_uci.py are here too
(`ckpt_path`, `map_path`, `tag`, `trials_path`, `pick_winner`), so the trainer and the readers share them.

    uv run experiments/uci/uci_data.py      # fetch + cache all sets, print the (n, d) check against Table 7
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from cvp.evaluation import results_layout as RL

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

DATA_DIR    = Path("data/uci")      # cache: one npz per set
N_FOLDS     = 5                     # Streamlining: 5-fold cross validation
SPLIT_SEED  = 0                     # KFold shuffle seed (fixed: folds are an immutable input)
VAL_FRAC    = 0.10                  # labelled validation share of each training fold: 0.1 / 0.2
REGIMES     = ("learned", "replica")   # learned (learned sigma, tempered ess) / replica (sigma = 1, ess = N)
NOISE_PROTOCOL = "val"              # val (sigma tuned on the validation MC NLPD) / train (the trained sigma)
CKPT_DIR    = Path("checkpoints/uci")
MODEL_TAG   = "uci_{name}"          # results/<MODEL_TAG><TAG_SUFFIX[regime]>/seed<fold>/...
TAG_SUFFIX  = {"learned": "", "replica": "_replica", "es": "_es"}
TRIALS_FILE = "sweep_arms_v3.jsonl" # the trainer's sweep trials, one JSON line each

# ══════════════════════════════════════════════════════════════════════════════

# name -> (ucimlrepo id, target column, hidden widths, (n, d) of Streamlining's Table 7)
DATASETS = {
    "servo": (87,  "class",                         (50,),     (167, 4)),
    "ld":    (60,  "drinks",                        (50,),     (345, 5)),
    "am":    (9,   "mpg",                           (50,),     (398, 7)),
    "rev":   (477, "Y house price of unit area",    (50,),     (414, 6)),
    "ff":    (162, "area",                          (50,),     (517, 12)),
    "itt":   (925, "aveOralF",                      (100,),    (1020, 33)),
    "ccs":   (165, "Concrete compressive strength", (100,),    (1030, 8)),
    "asn":   (291, "scaled-sound-pressure",         (100,),    (1503, 5)),
    "cac":   (183, "ViolentCrimesPerPop",           (100,),    (1994, 127)),
    "pt":    (189, "motor_UPDRS",                   (50, 50),  (5875, 19)),
    "ccpp":  (294, "PE",                            (50, 50),  (9568, 4)),
}
CAC_DROP = ("state", "county", "community", "communityname", "fold")
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _encode(name: str, X):
    """-> the float feature frame of one set (NaN = missing), per the module docstring."""
    X = X.copy()
    if name == "servo":
        for c in ("motor", "screw"):
            X[c] = X[c].map({k: i for i, k in enumerate("ABCDE")})
    elif name == "ff":
        X["month"] = X["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
        X["day"] = X["day"].map({d: i + 1 for i, d in enumerate(DAYS)})
    elif name == "itt":
        X["Gender"] = X["Gender"].map({"Male": 0, "Female": 1})
        X["Age"] = X["Age"].map(lambda s: float(s.split("-")[0].strip("+<>")))
        X["Ethnicity"] = X["Ethnicity"].map({e: i for i, e in enumerate(sorted(X["Ethnicity"].unique()))})
    elif name == "cac":
        X = X.drop(columns=list(CAC_DROP))
        X = X.replace("?", np.nan)
    X = X.astype(float)
    if X.isna().values.any() and name not in ("am", "itt", "cac"):
        raise ValueError(f"{name}: unexpected missing values after encoding")
    return X


def fetch(name: str) -> Path:
    """Fetch one set from ucimlrepo and cache it; -> the npz path."""
    from ucimlrepo import fetch_ucirepo
    uid, target, _, _ = DATASETS[name]
    d = fetch_ucirepo(id=uid)
    X = _encode(name, d.data.features)
    y = d.data.targets[target].astype(float).to_numpy()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.npz"
    np.savez(path, X=X.to_numpy(), y=y, columns=np.array(list(X.columns)), raw_d=d.data.features.shape[1])
    return path


def load_raw(name: str) -> dict:
    with np.load(DATA_DIR / f"{name}.npz", allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    if name == "itt":      # row 97 Distance 79 is a unit error (the column spans 0.5-0.92 m): 0.79
        col = list(raw["columns"]).index("Distance")
        if raw["X"][97, col] != 79:
            raise ValueError(f"itt row 97 Distance {raw['X'][97, col]}, expected the raw 79")
        raw["X"][97, col] = 0.79
    return raw


def fold_split(name: str, fold: int) -> dict:
    """-> standardised float32 tensors x/y for train / val / test of one fold, plus the y scale.

    Train = the training fold minus its seeded VAL_FRAC holdout (val); both standardised with train statistics.
    """
    raw = load_raw(name)
    X, y = raw["X"], raw["y"]
    tr_all, te = list(KFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED).split(X))[fold]
    perm = np.random.default_rng(fold).permutation(tr_all)
    n_val = round(VAL_FRAC * len(perm))
    va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    mu_x, sd_x = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
    if (sd_x == 0).any():
        raise ValueError(f"{name} fold {fold}: constant training column(s) {np.flatnonzero(sd_x == 0).tolist()}")
    mu_y, sd_y = y[tr].mean(), y[tr].std()
    out = {"y_mean": float(mu_y), "y_sd": float(sd_y), "idx": {"train": tr, "val": va, "test": te}}
    for split, idx in out["idx"].items():
        xs = np.nan_to_num((X[idx] - mu_x) / sd_x, nan=0.0)
        out[split] = (torch.tensor(xs, dtype=torch.float32),
                        torch.tensor((y[idx] - mu_y) / sd_y, dtype=torch.float32))
    return out


def tag(name: str, regime: str = "learned") -> str:
    return MODEL_TAG.format(name=name) + TAG_SUFFIX[regime]


def ckpt_path(name: str, fold: int, regime: str) -> Path:
    return CKPT_DIR / name / f"ivon{TAG_SUFFIX[regime]}_fold{fold}.pt"


def map_path(name: str, fold: int) -> Path:
    return CKPT_DIR / name / f"map_fold{fold}.pt"


def trials_path(name: str) -> Path:
    return RL.metrics_dir(tag(name), 0, "validate") / TRIALS_FILE


def pick_winner(name: str, regime: str = "learned") -> dict:
    """-> the sweep trial with the lowest objective, plus n_pass (the scored trials with MC NLPD below their MAP NLPD)
    and n_trials. Both regimes take the same winner."""
    rows = [json.loads(line) for line in trials_path(name).read_text().splitlines()]
    rows = [r for r in rows if not r["diverged"]]
    best = min(rows, key=lambda r: r["objective"])
    return {**best, "n_pass": sum(r["nlpd_mc"] < r["nlpd_map"] for r in rows), "n_trials": len(rows)}


def w_n_train(name: str) -> int:
    """Fold 0's N_train, which the sweep's absolute ess refers to (finals rescale ess to each fold's N_train)."""
    return int(fold_split(name, 0)["train"][0].shape[0])


def main() -> None:
    print(f"{'set':6s} {'n':>6s} {'d raw':>6s} {'d used':>6s}  Table 7 (n, d)   hidden   missing")
    for k, name in enumerate(DATASETS, 1):
        path = DATA_DIR / f"{name}.npz"
        if not path.exists():
            fetch(name)
        raw = load_raw(name)
        n, d = raw["X"].shape
        ref = DATASETS[name][3]
        ok = "OK" if (n, int(raw["raw_d"])) == ref else "MISMATCH"
        print(f"{name:6s} {n:6d} {int(raw['raw_d']):6d} {d:6d}  {ref!s:14s} {ok:8s} {DATASETS[name][2]!s:8s} "
                f"{int(np.isnan(raw['X']).sum())}   [{k}/{len(DATASETS)}]", flush=True)


if __name__ == "__main__":
    main()
