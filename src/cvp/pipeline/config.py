"""The one place for the sibling-repo roots and the pipeline's noise source.

Edit the roots here when the repo runs elsewhere; nothing else reads Path.home() for them. Every draw site of the
pipeline reads NOISE when it draws: "counter" uses cvp.sampling.counter_rng, so a draw depends only on its seed,
stream and batch or row index, the same on every device and in any order; "cuda" uses torch's generators
(reproducible on one GPU type only), the mode of every file and row written before "counter".
noise_of() reads the mode a stored file or row used.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

IVON_EXPERIMENTS = REPO.parent / "ivon-experiments"   # the IVON paper's repo (a sibling, as on every cluster we used): checkpoints, datasets
UNILM_IVON       = REPO.parent / "unilm_ivon"         # BEiT-3 checkpoints (spec adapters)
IVON_LORA        = REPO.parent / "ivon-lora"          # IVON-LoRA: its venv, code, checkpoints (adapters/llm.py)
BAYESIAN_PEFT    = REPO.parent / "bayesian-peft"      # BLoB: its venv, code, checkpoints (adapters/llm.py)
NOISE            = "counter"                          # "counter" (device- and order-independent) / "cuda" (old rows)
COMPILE          = os.environ.get("CVP_COMPILE", "1") != "0"   # networks over data under torch.compile on CUDA
#                                                       (cvp.pipeline.compiling); CVP_COMPILE=0: eager

# ══════════════════════════════════════════════════════════════════════════════

MAX_BLOCKS = 8   # the block protocol: up to 8 disjoint m-draw blocks per m (MC-m rows, the curve, rho_MI, ED floor)

# The noise streams of the MC draws: batch i of a stream draws with the seed batch_seed(stream, i), so a batch's draws
# do not depend on the batches before it. Streams 5 and 6 are taken by the stored VQA MC-256 completion draws.
TEACHER_STREAM  = 0    # capture: the train teacher
REF_STREAM      = 1    # capture: the test reference
CURVE_STREAM    = 2    # capture: the MC-m curve; the MC methods' test draws repeat its blocks
OOD_STREAM      = 3    # views/ood: an OOD set's reference
EXAMPLE_STREAM  = 4    # examples: the MC draws a stored reference lacks, batch i = test row i
FIT_STREAM      = 20   # MC methods: the fit pool draws
HOLD_STREAM     = 21   # MC methods: the holdout pool draws
FIT_REST_STREAM = 22   # MC methods: the fit rows outside the alpha subset (T fit only)
HYBRID_STREAM   = 23   # experiments/hybrid: the weight draws of the MC / CVP hybrids (cvp.pipeline.split)
HYBRID_POOL_STREAM  = 24   # experiments/hybrid/fit_hybrids.py: MC -> CVP's weight draws on the pool, batch i
HYBRID_FIT_STREAM   = 25   # fit_hybrids.py, variant a: the weight draws and eps of fit step i
HYBRID_HOLD_STREAM  = 26   # fit_hybrids.py, variant a: the weight draws and eps of holdout batch i
HYBRID_FIXED_STREAM = 27   # fit_hybrids.py, variants b and c: the eps points and weight draws of fixed set i
SEED_STRIDE     = 1_000_003

if NOISE not in ("cuda", "counter"):
    raise ValueError(f"NOISE {NOISE!r}: 'cuda' or 'counter'")


def noise_tag() -> dict:
    """The noise key of a new file or row: {} under "cuda" (the files written before "counter" carry none)."""
    return {} if NOISE == "cuda" else {"noise": NOISE}


def tf32() -> str:
    """The NVIDIA_TF32_OVERRIDE of this process as stored in a new file: "" when unset."""
    return os.environ.get("NVIDIA_TF32_OVERRIDE", "")


def sampler_rng() -> str:
    """The FlatSampler / KronSampler rng of NOISE: "torch" under "cuda", else "counter"."""
    return {"cuda": "torch", "counter": "counter"}[NOISE]


def noise_of(meta) -> str:
    """The noise mode a stored row (dict) or npz file (its .files) was drawn with; no "noise" key means "cuda"."""
    return str(meta["noise"]) if "noise" in (meta.files if hasattr(meta, "files") else meta) else "cuda"


def batch_seed(stream: int, i: int) -> int:
    """The seed of batch i of a noise stream: stream * SEED_STRIDE + i."""
    return stream * SEED_STRIDE + i
