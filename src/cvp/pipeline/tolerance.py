"""One tolerance policy for the pipeline's reproduction checks.

A check compares a value computed now with a stored file or report row. The regime follows from the stored side's
GPU type (STORED_GPU or the row's `gpu`; unrecorded: A100) against the current one, and from whether the draws
match (the same noise mode, and under "cuda" the same GPU type):
    same_gpu    probabilities 1e-5 absolute, metrics 1e-5 relative, mi_spearman 1e-4 (float32 ties)
    cross_gpu   probabilities and metrics 1e-3; mi_spearman recorded only
    new_draws   only CORE gates, at 1e-3 (accuracy: at least ACC_FLIPS flipped test images); the other metrics move
                with the draws and are recorded
    record      nothing gates
A metric gap is |new - old| / max(1, |old|); flops_rel is never compared. OVERRIDES replaces the tolerance
of a probability check for one model.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from cvp.evaluation import reports
from cvp.pipeline import config

CORE = ("kl_to_mc", "conf_absdiff", "entropy_absdiff", "nll", "acc", "brier")   # gate under new_draws (fill_holes'
#   GATE)
CHECKS = ("map", "port_map", "mean")   # probability checks: the MAP vs the pipeline's test reference (map_t, score) /
#   vs a ported reference file (spec port) / capture's recomputed same-draw reference
ACC_FLIPS = 10   # new_draws: near-tied images may flip their argmax; on a small test set 1e-3 is under one image
FLOAT32 = 1e-4   # a float64 statistic recomputed from its stored float32 inputs vs its stored value (the Proxy-EnD2
#   mkl: the official files agree to ~4e-8; the MI, the wrong statistic, differs by ~0.1-1)


UNRECORDED_GPU = "A100"   # the GPU of a stored capture or row that records none (A100s), unless STORED_GPU says
STORED_GPU = {(m, "teacher_train_seed"): "L40S" for m in ("cifar100_vitti4_ivon", "cifar100_vits4_ivon",
    "resisc45_vitb16_ivon", "isic2019_vitb16_ivon", "eyepacs_vitb16_ivon")}   # (model, file name prefix) -> the GPU
#   of the stored captures in results/<model>/ that were drawn elsewhere: these train teachers on the L40S


@dataclass(frozen=True)
class Override:
    """A declared tolerance of one probability check (tolerance.CHECKS) of `model`, why, and the date it was
    accepted; it replaces the regime's tolerance (tolerance.probs_tol)."""
    model: str
    check: str
    tol: float
    why: str
    date: str


OVERRIDES = (
    Override("cifar100_vitb16_laplace", "port_map", 1e-2, "today's adapter MAP differs from the map_probs that "
        "the Laplace fit stored in test_kron_seed<N>_mc256.npz by 0.0033 / 0.0078 / 0.0039 "
        "(seeds 0 / 1 / 2): small enough, the paper values stay", "2026-11-17"),
    *(Override(m, "map", 1e-2, "the LLM Network's MAP forward (the int8 base dequantised to fp32) differs from the "
        "producer captures' test_map by up to 3.8e-4 / 5.9e-4 / 4.2e-4 / 1.7e-3 on the first test batch (OBQA / ARC-C "
        "IVON-LoRA seed 21, BLoB seed 1), 4.0e-3 on ARC-C IVON-LoRA seed 42", "2026-11-20") for m in ("obqa_llama2_lora_ivon", "arcc_llama2_lora_ivon",
        "obqa_llama2_lora_blob", "arcc_llama2_lora_blob")),
)


@dataclass(frozen=True)
class Policy:
    probs: float | None         # max |recomputed - stored| probability; None: no probability check holds
    metric: float | None        # max relative gap of a gating metric; None: nothing gates
    mi_spearman: float | None   # mi_spearman's own tolerance; None: recorded only
    gate: tuple | None = None   # the keys that gate; None: every compared key


POLICIES = {
    "same_gpu": Policy(1e-5, 1e-5, 1e-4),
    "cross_gpu": Policy(1e-3, 1e-3, None),
    "new_draws": Policy(None, 1e-3, None, CORE),
    "record": Policy(None, None, None, ()),
}
REGIMES = tuple(POLICIES)


def gpu_short(name: str) -> str:
    return re.split(r"[- ]", name.removeprefix("NVIDIA "))[0]


def gpu_type(name: str | None) -> str:
    """The short type of a GPU name ("NVIDIA A100-SXM4-80GB" -> "A100"); None (unrecorded): UNRECORDED_GPU, the GPU
    of the ported rows."""
    return UNRECORDED_GPU if name is None else gpu_short(name)


def stored_gpu(path: Path) -> str | None:
    """The GPU type STORED_GPU names for a capture file in a model folder (results/<model>/<file>), else None."""
    p = Path(path)
    return next((g for (m, prefix), g in STORED_GPU.items() if p.parent.name == m and p.name.startswith(prefix)), None)


def file_gpu(path: Path) -> str:
    """The GPU type of a stored capture file: stored_gpu, else UNRECORDED_GPU."""
    return stored_gpu(path) or UNRECORDED_GPU


def device_gpu(dev: torch.device) -> str:
    """The GPU name of a device ("cpu" off the GPU)."""
    return torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"


def regime(stored_gpu: str | None, gpu: str, same_draws: bool = True) -> str:
    """same_gpu / cross_gpu from the two GPU types (names or short types; None: unrecorded, A100); new_draws when the
    draws differ."""
    if not same_draws:
        return "new_draws"
    return "same_gpu" if gpu_type(stored_gpu) == gpu_type(gpu) else "cross_gpu"


def row_regime(stored_gpu: str | None, gpu: str, stored_noise: str) -> str:
    """The regime of a report-row comparison. A row holds sampled outputs (CVP's sampled softmax, MC, L-EDD): they
    are the same draws only when the stored row's noise mode is config.NOISE, and under "cuda" only on the same GPU
    type. Otherwise the draws are new (new_draws)."""
    same = stored_noise == config.NOISE and (config.NOISE == "counter" or gpu_type(stored_gpu) == gpu_type(gpu))
    return regime(stored_gpu, gpu, same)


def probs_tol(model: str, regime_: str, check: str = "map") -> float:
    """The max |recomputed - stored| probability of `check` on `model`: its override in OVERRIDES, else the regime's;
    raises under a regime without probability checks."""
    if check not in CHECKS:
        raise ValueError(f"check {check!r}: one of {CHECKS}")
    over = [o.tol for o in OVERRIDES if o.model == model and o.check == check]
    if over:
        return over[0]
    tol = POLICIES[regime_].probs
    if tol is None:
        raise RuntimeError(f"{model}: no {check} check holds under {regime_} (the draws differ)")
    return tol


@dataclass
class Comparison:
    gaps: dict   # every compared key -> its relative gap
    bad: dict    # the gating keys above their tolerance -> (old, new)

    @property
    def worst(self) -> float:
        return max(self.gaps.values(), default=0.0)


def compare(old: dict, new: dict, regime_: str, n_test: int | None = None) -> Comparison:
    """The relative gap of every reports.REQUIRED metric but flops_rel that both rows hold as a number, and the keys
    the regime gates that exceed their tolerance. Under new_draws with n_test given, accuracy gates at
    max(1e-3, ACC_FLIPS / n_test)."""
    p = POLICIES[regime_]
    gaps = {k: abs(new[k] - old[k]) / max(1.0, abs(old[k])) for k in reports.REQUIRED
        if k != "flops_rel" and isinstance(old.get(k), float | int) and isinstance(new.get(k), float | int)}
    bad = {}
    for k, g in gaps.items():
        tol = p.mi_spearman if k == "mi_spearman" else p.metric
        if k == "acc" and regime_ == "new_draws" and n_test:
            tol = max(tol, ACC_FLIPS / n_test)
        if tol is not None and (p.gate is None or k in p.gate) and g > tol:
            bad[k] = (old[k], new[k])
    return Comparison(gaps, bad)
