"""The one implementation of a report row's metrics: the distance of a method's
predictive to the MC reference (KL, |Δconf|, |ΔH|, Pearson(H), |ΔMI|, Pearson(MI)) and its label metrics (NLL, accuracy
as a fraction, and `downstream`: ECE, AURC, Brier, C@R), for a K-way softmax or multiple-choice head (`compare`) and for VQAv2's
per-answer sigmoid head (`compare_sigmoid`: Bernoulli KL / entropy summed over answers, BCE and the VQA score).
`uncertainty` gives the default metric set (mean entropy, MI, expected entropy and confidence; the error-detection
AUROC), `ood_auroc` the OOD-detection AUROC, both from per-example records (`auroc`).
Every scorer imports these; the per-family copies are gone. Torch only (plus cvp.evaluation.label_metrics): the LLM venvs
import it too.
"""
import numpy as np
import torch

from cvp.evaluation.label_metrics import (
    AURC,
    AdaptiveCalibrationError,
    CoverageAtRisk,
    ExpectedCalibrationError,
    compute_vqav2_accuracy,
)
from cvp.evaluation.reports import RISKS  # re-exported: the scorers import it from here

N_BINS = 15                   # ECE and ACE bins, as the published metrics
BERN_EPS = 1e-7               # probability clamp of the sigmoid head (the VQA specs' BCE convention)


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def per_image_kl(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per input: p the MC reference, q the method."""
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1)


def reference(mean: torch.Tensor, mean_draw_entropy: torch.Tensor, y) -> dict:
    """The MC reference a row is scored against: its mean predictive [N, K], H, MI = H - mean draw entropy, labels
    (None on an OOD set: no label metrics)."""
    h = entropy(mean)
    return {"mean": mean, "H": h, "MI": h - mean_draw_entropy, "y": y}


def downstream(q: torch.Tensor, y: torch.Tensor, vqa: bool = False) -> dict:
    """{ece, ace, aurc, brier, C@<r> for r in RISKS} of predictive q [N, K] against labels y: class indices [N], or VQA
    soft labels [N, A] (vqa=True: "right" is the soft VQA score of the predicted answer, Brier sums over answers)."""
    q, y = q.float().cpu(), y.cpu()
    conf = q.max(-1).values
    if vqa:
        correct = compute_vqav2_accuracy(q, y.float()) / 100
        brier = ((q - y.float()) ** 2).sum(-1).mean()
    else:
        correct = (q.argmax(-1) == y.long()).float()
        brier = ((q - torch.nn.functional.one_hot(y.long(), q.shape[-1]).float()) ** 2).sum(-1).mean()
    return {"ece": ExpectedCalibrationError(N_BINS).compute(correct, conf).item(),
        "ace": AdaptiveCalibrationError(N_BINS).compute(correct, conf).item(),
        "aurc": AURC().compute(correct, conf).item(), "brier": brier.item(),
        **{k: v.item() for k, v in CoverageAtRisk(list(RISKS)).compute(correct, conf).items()}}


def compare(q: torch.Tensor, mi, ref: dict) -> dict:
    """One row: predictive q [N, K] (and its MI [N], None for a point-mass method) against the reference. Runs on
    the reference's device ([40000, 1000] float32 is 160 MB per operand)."""
    p, y = ref["mean"], ref["y"]
    q = q.float().to(p.device)
    hq = entropy(q)
    mi = None if mi is None else mi.float().to(p.device)
    return {"kl_to_mc": per_image_kl(q, p).mean().item(),
        "conf_absdiff": (q.max(-1).values - p.max(-1).values).abs().mean().item(),
        "entropy_absdiff": (hq - ref["H"]).abs().mean().item(),
        "entropy_pearson": torch.corrcoef(torch.stack([hq, ref["H"]]))[0, 1].item(),
        "mi_absdiff": None if mi is None else (mi - ref["MI"]).abs().mean().item(),
        "mi_pearson": None if mi is None else torch.corrcoef(torch.stack([mi, ref["MI"]]))[0, 1].item(),
        "nll": None if y is None else -q.gather(-1, y[:, None]).clamp_min(1e-12).log().mean().item(),
        "acc": None if y is None else (q.argmax(-1) == y).float().mean().item(),
        **({} if y is None else downstream(q, y))}


def per_image(q: torch.Tensor, mi, ref: dict) -> dict:
    """Signed per-input differences method - MC (plus the KL), float32 numpy; MI is NaN for a point-mass method."""
    p = ref["mean"]
    q = q.float().to(p.device)
    out = {"kl": per_image_kl(q, p), "conf": q.max(-1).values - p.max(-1).values, "H": entropy(q) - ref["H"],
        "mi": torch.full_like(ref["H"], float("nan")) if mi is None else mi.float().to(p.device) - ref["MI"]}
    return {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}


def per_example(q: torch.Tensor, mi, ref: dict) -> dict:
    """What every scorer stores per input and method (every method and seed, so that later metrics are
    CPU arithmetic): predicted class, confidence, correctness, NLL and Brier of the true label, entropy, MI (NaN for a
    point-mass method) and KL to MC. float32 (float16 ties would move AURC, C@R and rank correlations; ~36 B per input
    and method: 40k ImageNet images x 50 methods = 72 MB per seed); the class int32. Softmax / choice heads."""
    p, y = ref["mean"], ref["y"]
    q = q.float().to(p.device)
    conf, pred = q.max(-1)
    out = {"pred": pred.int(), "conf": conf, "entropy": entropy(q), "kl": per_image_kl(q, p),
        "mi": torch.full_like(conf, float("nan")) if mi is None else mi.float().to(p.device)}
    if y is not None:
        y = y.to(p.device)
        out |= {"correct": (pred == y).float(), "nll": -q.gather(-1, y[:, None])[:, 0].clamp_min(1e-12).log(),
            "brier": ((q - torch.nn.functional.one_hot(y.long(), q.shape[-1]).float()) ** 2).sum(-1)}
    return {k: v.cpu().numpy() for k, v in out.items()}


def bern_entropy(p: torch.Tensor) -> torch.Tensor:
    """Summed over answers: [..., K] -> [...]."""
    p = p.clamp(BERN_EPS, 1 - BERN_EPS)
    return -(p * p.log() + (1 - p) * (1 - p).log()).sum(-1)


def bern_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(Bern(p) || Bern(q)) summed over answers: [N, K] -> [N]."""
    p, q = p.clamp(BERN_EPS, 1 - BERN_EPS), q.clamp(BERN_EPS, 1 - BERN_EPS)
    return (p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())).sum(-1)


def bce(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    q = q.clamp(BERN_EPS, 1 - BERN_EPS)
    return -(y * q.log() + (1 - y) * (1 - q).log()).sum(-1)


def compare_sigmoid(q: torch.Tensor, mi, ref: dict) -> tuple[dict, torch.Tensor]:
    """(row, per-question KL) of the per-answer sigmoid predictive q [N, A] against ref = {"p": MC mean, "H", "MI",
    "y": soft VQA labels [N, A]}; the label metrics are bce, vqa_score and downstream(vqa=True)."""
    p, y = ref["p"], ref["y"]
    kl, h = bern_kl(p, q), bern_entropy(q)
    corr = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    row = {"kl_to_mc": kl.mean().item(), "conf_absdiff": (q.max(-1).values - p.max(-1).values).abs().mean().item(),
        "entropy_absdiff": (h - ref["H"]).abs().mean().item(), "entropy_pearson": corr(h, ref["H"]),
        "mi_absdiff": None if mi is None else (mi - ref["MI"]).abs().mean().item(),
        "mi_pearson": None if mi is None else corr(mi, ref["MI"]),
        "bce": bce(q, y).mean().item(), "vqa_score": (compute_vqav2_accuracy(q, y) / 100).mean().item(),
        **downstream(q, y, vqa=True)}
    return row, kl


def per_example_sigmoid(q: torch.Tensor, mi, ref: dict) -> dict:
    """per_example for the per-answer sigmoid head (VQAv2), the fields compare_sigmoid averages: top answer (pred) and
    its probability (conf), summed Bernoulli entropy and KL to MC, MI (NaN for a point-mass method), correct = the soft
    VQA score of the top answer in [0, 1], bce and brier summed over answers. float32, pred int32."""
    p, y = ref["p"], ref["y"]
    q = q.float().to(p.device)
    conf, pred = q.max(-1)
    out = {"pred": pred.int(), "conf": conf, "entropy": bern_entropy(q), "kl": bern_kl(p, q),
        "mi": torch.full_like(conf, float("nan")) if mi is None else mi.float().to(p.device)}
    if y is not None:
        y = y.float().to(p.device)
        out |= {"correct": compute_vqav2_accuracy(q, y) / 100, "bce": bce(q, y), "brier": ((q - y) ** 2).sum(-1)}
    return {k: v.float().cpu().numpy() if k != "pred" else v.cpu().numpy() for k, v in out.items()}


def auroc(score, pos) -> float | None:
    """The AUROC of `score` for telling positives from negatives, in float64. pos [N] in [0, 1] is each example's weight
    as a positive, and 1 - pos its weight as a negative: a 0 / 1 pos gives the plain AUROC, a soft pos (the sigmoid
    head's VQA score) weighs each pair. Equal scores count one half. Returns None when the positives or the negatives
    have no weight; raises on a NaN score."""
    s, w = torch.as_tensor(score).double().flatten(), torch.as_tensor(pos).double().flatten()
    if torch.isnan(s).any():
        raise ValueError("auroc: a NaN score")
    w_pos, w_neg = w.sum(), (1 - w).sum()
    if w_pos <= 0 or w_neg <= 0:
        return None
    _, inv = torch.unique(s, sorted=True, return_inverse=True)
    n_groups = int(inv.max()) + 1
    p = torch.zeros(n_groups, dtype=torch.float64).index_add_(0, inv, w)
    n = torch.zeros(n_groups, dtype=torch.float64).index_add_(0, inv, 1 - w)
    below = torch.cumsum(n, 0) - n
    return ((p * (below + 0.5 * n)).sum() / (w_pos * w_neg)).item()


def uncertainty(conf, entropy, mi, correct=None) -> dict:
    """The default metric set of one predictive from its per-example confidence, entropy and MI [N] (MI all NaN: a
    point mass) and its correctness [N] in [0, 1] (None: no labels). It returns the means of the confidence, of the
    entropy (total), of the MI (epistemic) and of the expected entropy H - MI (aleatoric), and with labels the
    error-detection AUROC of the entropy and of the MI (an error is a positive of weight 1 - correctness). On a point
    mass mi_mean, aleatoric_mean and mi_auroc_err are None; an AUROC is None when every example is right or every
    one is wrong."""
    conf, h, mi = (torch.as_tensor(v).double().cpu() for v in (conf, entropy, mi))
    point = bool(torch.isnan(mi).all())
    out = {"entropy_mean": h.mean().item(), "mi_mean": None if point else mi.mean().item(),
        "aleatoric_mean": None if point else (h - mi).mean().item(), "conf_mean": conf.mean().item()}
    if correct is not None:
        err = 1 - torch.as_tensor(correct).double().cpu()
        out |= {"entropy_auroc_err": auroc(h, err), "mi_auroc_err": None if point else auroc(mi, err)}
    return out


def ood_auroc(id_rec: dict, ood_rec: dict) -> dict:
    """The OOD-detection AUROC of one method from its per-example records (per_example fields entropy and mi) on the ID
    test set and on an OOD set: an OOD example is a positive, the score is the entropy or the MI. ood_auroc_mi is None
    for a point mass (MI all NaN)."""
    cat = lambda k: torch.cat([torch.as_tensor(id_rec[k]), torch.as_tensor(ood_rec[k])]).double()
    pos = torch.cat([torch.zeros(len(id_rec["entropy"])), torch.ones(len(ood_rec["entropy"]))])
    mi = cat("mi")
    return {"ood_auroc_entropy": auroc(cat("entropy"), pos),
        "ood_auroc_mi": None if torch.isnan(mi).all() else auroc(mi, pos)}
