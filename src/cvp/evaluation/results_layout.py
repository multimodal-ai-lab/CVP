"""Where the labelled evaluation outputs live: the one owner of the `results/` path convention.

    results/<model>/seed<N>/<phase>_metrics/    metrics dicts, runs_metrics.json, timing csv
    results/<model>/seed<N>/<phase>_samples/    per-example records (npz), one per source

A phase directory holds no subdirectories: a per-config record is "<config>.npz" and its timing
"<config>_timing.csv". ResNet-50 adds a third phase, "full". `EVAL_TO_MODEL` maps eval names onto the
model directories; AdVQA's configs live inside the base VQA model (results/vqav2_beit3_ivon/seed3/test/advqa_*).

Usage: `metrics_dir(model, seed, "test")`, `samples_dir(model, seed, "test")`.
"""
import re
from pathlib import Path

RESULTS_ROOT = Path("results")

# Eval-CLI name -> flat model directory. The eval CLI named runs after the dataset+backbone;
# the flat tree names them after the model. Both halves are kept so callers can pass either.
EVAL_TO_MODEL = {
    "vqav2_vilt":       "viltvqa",
    "vqav2_b3b":        "vqav2_beit3_ivon",
    "nlvr2_b3b":        "beitnlvr2",
    "advqa_vilt":       "viltvqa",
    "advqa_b3b":        "vqav2_beit3_ivon",
    "cifar10_subtiny":   "cifar10_subtiny",
    "cifar100_hf":      "cifar100_hf",
    "resnet50_imagenet": "imagenet_resnet50_ivon/labelled",
    # Pipeline resnet runs live beside — never inside — the
    # published split_X tree.
    "resnet50_pipeline": "resnet50_pipeline",
    # Retrained IVON checkpoints (vit-subtiny_ivonnew, vit-b16_ivonnew) write to
    # parallel trees; listed so a name resolves explicitly instead of via the
    # identity fallback, which would swallow a typo.
    "cifar10_subtiny_ivonnew": "cifar10_subtiny_ivonnew",
    "cifar10_subtiny_ivonnew_2": "cifar10_subtiny_ivonnew_2",   # v3-sweep recipe
    "cifar10_subtiny_ivonnew_2_trainval80": "cifar10_subtiny_ivonnew_2_trainval80",   # same recipe, train + 80% val
    "cifar10_subtiny_ivonnew_2_trainval100": "cifar10_vitsubtiny_ivon",   # same recipe, all 50k, last epoch
    "cifar100_hf_ivonnew":     "cifar100_vitb16_ivon",
    "vqav2_vilt_ivonnew":      "viltvqa_ivonnew",          # starfish ivon2 retrain of the 1c sweep winner
    "vqav2_vilt_ivonnew_trainval": "vqav2_vilt_ivon",   # same recipe on traindev + val_val, last epoch
    **{f"vqav2_vilt_ivonnew_h{h}": f"viltvqa_ivonnew_h{h}" for h in (1000, 2000, 5000, 10000)},   # val_val minus a holdout
}

LOGS_ROOT = Path("logs")   # run logs only — never results; see logs_mirror()


def logs_mirror(path: Path) -> Path:
    """-> the logs/ counterpart of a path under results/.

    A run log is the stdout of the job that produced a result, not the result: it is
    rewritten on every re-run, it is worthless once the numbers are extracted, and 209 of
    them accumulated inside the results tree before being deleted. Keeping them in a
    parallel tree means results/ holds only results, while a run's log is still findable
    from its results path by swapping the root.

    Raises rather than guessing for a path outside results/, since silently writing a log
    to some other tree is how they end up scattered again.
    """
    parts = Path(path).parts
    root = RESULTS_ROOT.name
    if root not in parts:
        raise ValueError(f"{path} is not under {root}/ — no logs mirror for it")
    return LOGS_ROOT.joinpath(*parts[parts.index(root) + 1:])


RUNS_METRICS_NAME = "runs_metrics.json"
METRICS_SUFFIX    = "_metrics"
SAMPLES_SUFFIX    = "_samples"


def model_dir(model: str, root: Path = RESULTS_ROOT) -> Path:
    """-> results/<model>, accepting either an eval-CLI name or a flat model name."""
    return root / EVAL_TO_MODEL.get(model, model)


def seed_dir(model: str, seed: int | str, root: Path = RESULTS_ROOT) -> Path:
    """-> results/<model>/seed<N>."""
    seed = seed if str(seed).startswith("seed") else f"seed{seed}"
    return model_dir(model, root) / str(seed)


def metrics_dir(model: str, seed: int | str, phase: str, root: Path = RESULTS_ROOT) -> Path:
    """-> results/<model>/seed<N>/<phase>_metrics: metrics dicts, runs_metrics.json, timing."""
    return seed_dir(model, seed, root) / f"{phase}{METRICS_SUFFIX}"


def samples_dir(model: str, seed: int | str, phase: str, root: Path = RESULTS_ROOT) -> Path:
    """-> results/<model>/seed<N>/<phase>_samples: per-example records, one npz per source."""
    return seed_dir(model, seed, root) / f"{phase}{SAMPLES_SUFFIX}"


def gpu_tag(device_name: str) -> str:
    """-> the directory name for a GPU, from torch.cuda.get_device_name().

    "NVIDIA A100-SXM4-80GB" -> "a100-sxm4-80gb", "NVIDIA L40S" -> "l40s". Every script of
    the campaign derives it here, so one card cannot land under two names.
    """
    name = device_name.lower().removeprefix("nvidia ").strip()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def job_manifest_dir(date: str, job: str, job_id: str, root: Path = RESULTS_ROOT) -> Path:
    """-> results/_manifests/<date>_<job>_<job_id>: one launched job's manifest.yaml + code.tar.gz (layer 1 of the
    run manifests, archive/docs/experiment_configs_handoff.md; written by scripts/run_manifest.py).
    """
    return root / "_manifests" / f"{date}_{job}_{job_id}"

