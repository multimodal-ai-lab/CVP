"""The head-specific arithmetic of the pipeline, free of cvp.models (torch, numpy, cvp.evaluation only).

The LLM venvs import it too. The heads are softmax (K-way), choice (the LLMs' answer letters, scored as softmax)
and sigmoid (VQAv2's independent per-answer sigmoids). The sigmoid head sums the Bernoulli KL and entropy over
answers and scores bce / vqa_score in place of nll / acc. It stores labels sparsely ([N, 10] answer indices and
scores, pad -1). Its test capture keeps each question's TOP_K answers' draws, and its energy distance compares them
in the Bernoulli embedding [p, 1 - p]. OBJECTIVES is the table of the fit objectives (the loss a fit minimises).
"""
import numpy as np
import torch
import torch.nn.functional as F

from cvp.evaluation import fidelity, reports
from cvp.evaluation.fidelity import N_BINS, RISKS
from cvp.evaluation.label_metrics import AURC, AdaptiveCalibrationError, CoverageAtRisk, ExpectedCalibrationError

N_LABELS = 10      # VQAv2: at most 10 distinct annotator answers per question (sparse label width)
TOP_K    = 32      # VQAv2: answers per question whose MC draws the test capture stores (by MC mean probability)


def check(head: str) -> str:
    if head not in reports.HEADS:
        raise ValueError(f"head {head!r} not in {reports.HEADS}")
    return head


def probs(head: str, z: torch.Tensor) -> torch.Tensor:
    """The predictive of logits z [..., K]."""
    return torch.sigmoid(z) if check(head) == "sigmoid" else F.softmax(z, -1)


def entropy(head: str, p: torch.Tensor) -> torch.Tensor:
    """Predictive entropy [..., K] -> [...]: the categorical entropy, or the Bernoulli entropy summed over answers."""
    return fidelity.bern_entropy(p) if check(head) == "sigmoid" else fidelity.entropy(p)


def member_kl(pbar: torch.Tensor, mean_logp: torch.Tensor) -> torch.Tensor:
    """The official Proxy-EnD2 statistic (Ryabinin, Malinin & Gales, NeurIPS 2021, Eq. 17: beta0 = (K - 1) / (2 mkl)):
    mkl = sum_k pbar_k (ln pbar_k - mean_m ln p_mk) = the mean member KL(pbar || p_m), from the mean predictive pbar and
    the per-class mean log-probability over the draws (both float64, [..., K] -> [...]; 0 ln 0 = 0). Not the MI
    E_m KL(p_m || pbar) = H(pbar) - E_m H(p_m), which older teachers store as `mkl`."""
    return (torch.xlogy(pbar, pbar) - pbar * mean_logp).sum(-1)


def label_metrics(head: str) -> tuple:
    return reports.LABEL_SIGMOID if check(head) == "sigmoid" else reports.LABEL


def reference(head: str, mean: torch.Tensor, mean_draw_entropy: torch.Tensor, y) -> dict:
    """The MC reference a row is scored against (fidelity.reference; the sigmoid head's also under "p", the key
    compare_sigmoid reads). y: class indices [N], or the sigmoid head's DENSE soft labels [N, A]."""
    if check(head) != "sigmoid":
        return fidelity.reference(mean, mean_draw_entropy, y)
    h = fidelity.bern_entropy(mean)
    return {"mean": mean, "p": mean, "H": h, "MI": h - mean_draw_entropy, "y": y}


def compare(head: str, q: torch.Tensor, mi, ref: dict) -> dict:
    """One row: the fidelity and label metrics and the default metric set (default_set) of predictive q."""
    if check(head) != "sigmoid":
        row = fidelity.compare(q, mi, ref)
    else:
        dev = ref["p"].device
        row = fidelity.compare_sigmoid(q.float().to(dev), None if mi is None else mi.float().to(dev), ref)[0]
    return row | default_set(per_example(head, q, mi, ref))


def default_set(rec: dict) -> dict:
    """fidelity.uncertainty of a per-example record (per_example fields; the error-detection AUROC where it holds
    `correct`)."""
    return fidelity.uncertainty(rec["conf"], rec["entropy"], rec["mi"], rec.get("correct"))


def per_example(head: str, q: torch.Tensor, mi, ref: dict) -> dict:
    if check(head) != "sigmoid":
        return fidelity.per_example(q, mi, ref)
    return fidelity.per_example_sigmoid(q, mi, ref)


def reference_row(head: str, pm: torch.Tensor, y) -> dict:
    """The MC reference's own label metrics (the report's mc_reference)."""
    if check(head) == "sigmoid":
        y = y.float()
        return {"bce": fidelity.bce(pm, y).mean().item(), "vqa_score": (fidelity.compute_vqav2_accuracy(pm, y) / 100)
            .mean().item(), **fidelity.downstream(pm, y, vqa=True)}
    return {"nll": -pm.gather(-1, y[:, None]).clamp_min(1e-12).log().mean().item(),
        "acc": (pm.argmax(-1) == y).float().mean().item(), **fidelity.downstream(pm, y)}


def downstream_from(correct: torch.Tensor, conf: torch.Tensor, brier: torch.Tensor) -> dict:
    """fidelity.downstream from per-example (correctness, confidence, Brier): the same metric objects."""
    return {"ece": ExpectedCalibrationError(N_BINS).compute(correct, conf).item(),
        "ace": AdaptiveCalibrationError(N_BINS).compute(correct, conf).item(),
        "aurc": AURC().compute(correct, conf).item(), "brier": brier.mean().item(),
        **{k: v.item() for k, v in CoverageAtRisk(list(RISKS)).compute(correct, conf).items()}}


def from_record(head: str, rec: dict, ref_rec: dict) -> dict:
    """Every non-ED metric of a method from its per-example record and the reference's (per_example fields)."""
    t = {k: torch.as_tensor(v) for k, v in rec.items()}
    r = {k: torch.as_tensor(v) for k, v in ref_rec.items()}
    corr = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    point = bool(torch.isnan(t["mi"]).all())
    loss = {"bce": t["bce"].mean().item(), "vqa_score": t["correct"].mean().item()} if check(head) == "sigmoid" \
        else {"nll": t["nll"].mean().item(), "acc": t["correct"].mean().item()}
    return {"kl_to_mc": t["kl"].mean().item(), "conf_absdiff": (t["conf"] - r["conf"]).abs().mean().item(),
        "entropy_absdiff": (t["entropy"] - r["entropy"]).abs().mean().item(),
        "entropy_pearson": corr(t["entropy"], r["entropy"]),
        "mi_absdiff": None if point else (t["mi"] - r["mi"]).abs().mean().item(),
        "mi_pearson": None if point else corr(t["mi"], r["mi"]), **loss,
        **downstream_from(t["correct"], t["conf"], t["brier"]), **default_set(rec)}


def teacher_kl(head: str, target: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Mean KL(teacher || head(z)) over examples, float64-safe: the objective of map_t (z = MAP logits / T) and map_vs
    (z = w * MAP logits + b). softmax / choice: the categorical KL; sigmoid: the Bernoulli KL summed over answers (the
    teacher's per-answer BCE minus its entropy, so the same minimiser as the specs' BCE objective)."""
    if check(head) == "sigmoid":
        return fidelity.bern_kl(target, torch.sigmoid(z)).mean()
    return (target * (target.clamp_min(1e-300).log() - F.log_softmax(z, -1))).sum(-1).mean()


def kl_rows(head: str, target: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Per-example KL(teacher || q) of a predictive q [N, K] -> [N]: categorical (xlogy: 0 log 0 = 0), or the
    Bernoulli KL summed over answers."""
    if check(head) == "sigmoid":
        return fidelity.bern_kl(target, q)
    return (torch.special.xlogy(target, target) - torch.special.xlogy(target, q)).sum(-1)


OBJECTIVES = {   # a fitted method's objective -> (its fit target, the loss that each method's own fit loss becomes)
    "kl_teacher": ("teacher", ("KL(teacher || predictive): the soft-target CE (twins, BDK) or the KL (MAP + T / "
        "VS) to the MC teacher's probabilities; sigmoid: per answer, summed")),
    "label_nll": ("labels", ("the NLL of the labels: the same losses on one-hot targets (label_target); sigmoid: "
        "the BCE of the soft VQA scores, summed over answers")),
}


def label_target(head: str, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """The labels as a fit target [N, K] float32 (objective label_nll): the one-hot class indices y [N] (softmax /
    choice), or the dense soft VQA scores y [N, A] (sigmoid); raises on labels of another shape."""
    y = torch.as_tensor(y)
    want = 2 if check(head) == "sigmoid" else 1
    if y.ndim != want:
        raise ValueError(f"{head} head: labels of shape {tuple(y.shape)}, expected {want} dimension(s)")
    return y.float() if head == "sigmoid" else F.one_hot(y.long(), n_classes).float()


def teacher_ce(head: str, q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean soft-target cross-entropy of a predictive q to the teacher's: categorical, or the per-answer BCE summed
    over answers (the VQA specs' nll_batch, clamp 1e-7)."""
    if check(head) == "sigmoid":
        return fidelity.bce(q, target).mean()
    return -(target * q.clamp_min(1e-12).log()).sum(-1).mean()


# ── VQAv2 labels and draws ───────────────────────────────────────────────────

def sparse_labels(y: torch.Tensor | np.ndarray, k: int = N_LABELS) -> tuple[np.ndarray, np.ndarray]:
    """Dense soft labels [N, A] -> (answer indices int32 [N, k], their scores float32 [N, k]), the nonzero answers
    of each row in index order, pad -1; raises on a row with more than k."""
    y = np.asarray(y, dtype=np.float32)
    nz = y > 0
    if nz.sum(1).max(initial=0) > k:
        raise ValueError(f"a question has {nz.sum(1).max()} nonzero answers, more than {k}")
    idx = np.full((len(y), k), -1, np.int32)
    score = np.full((len(y), k), -1, np.float32)
    rows, cols = np.nonzero(nz)
    slot = np.concatenate([np.arange(c) for c in nz.sum(1)]) if len(rows) else np.zeros(0, int)
    idx[rows, slot], score[rows, slot] = cols, y[rows, cols]
    return idx, score


def dense_labels(idx: np.ndarray, score: np.ndarray, n_answers: int) -> torch.Tensor:
    """sparse_labels' inverse: [N, n_answers] float32."""
    y = torch.zeros(len(idx), n_answers)
    rows, slot = np.nonzero(np.asarray(idx) >= 0)
    y[torch.as_tensor(rows), torch.as_tensor(np.asarray(idx)[rows, slot]).long()] = torch.as_tensor(
        np.asarray(score)[rows, slot], dtype=torch.float32)
    return y


def bernoulli_embedding(p: torch.Tensor) -> torch.Tensor:
    """The VQA energy distance's features of per-answer probabilities [..., K] -> [..., 2K]: [p, 1 - p] in p's dtype
    (cvp_spread_select.full_ed / load_val_draws; its Hellinger geometry takes the square root of each entry)."""
    return torch.cat([p, 1 - p], -1)


def top_answers(mean: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """The k answers of highest MC mean probability per question [N, k] (int64, descending)."""
    return mean.topk(k, -1).indices
