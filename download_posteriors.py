"""Download the paper's posteriors from the Hugging Face Hub into the places where the pipeline reads them.

For each model it fetches the first seed's posterior, that seed's fitted CVP and Streamlining scales
(results/<model id>/fit_<method>_seed<N>.pt) and the reports of every seed (results/<model id>/report_seed<N>.json).
Files that already exist are skipped.

    uv run download_posteriors.py                                  # the models and their repositories
    uv run download_posteriors.py --models dtd_vitb16_ivon         # one model
    uv run download_posteriors.py --models all                     # every model, about 19 GB
    uv run download_posteriors.py --models all --dry_run           # the files and where they go
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

OWNER = "tobiwiecz"        # the Hugging Face account or organization that holds the repositories
STAGE = ".hf_download"     # download folder below this directory; each file moves to its place from there

# ══════════════════════════════════════════════════════════════════════════════

REPO = Path(__file__).resolve().parent
CNNS = [f"{s}_{a}_ivon" for s in ("cifar10", "cifar100", "tinyimagenet")
    for a in ("resnet20", "preresnet110", "resnet18wide", "densenet121")]
REPOS = {   # Hub repository -> its models
    "cvp-cnn-ivon": CNNS,
    "cvp-vit-ivon": ["cifar100_vitti4_ivon", "cifar100_vits4_ivon", "cifar10_vitsubtiny_ivon", "cifar100_vitb16_ivon",
        "dtd_vitb16_ivon", "resisc45_vitb16_ivon", "dtd_vitb16_last2_ivon", "resisc45_vitb16_last2_ivon"],
    "cvp-medical-ivon": ["isic2019_vitb16_ivon", "eyepacs_vitb16_ivon", "isic2019_resnet18_ivon"],
    "cvp-imagenet-resnet50-ivon": ["imagenet_resnet50_ivon"],
    "cvp-vitb16-laplace": ["cifar100_vitb16_laplace"],
    "cvp-vlm-ivon": ["nlvr2_beit3_ivon", "vqav2_vilt_ivon", "vqav2_beit3_ivon"],
    "cvp-llama2-lora": ["obqa_llama2_lora_ivon", "arcc_llama2_lora_ivon", "obqa_llama2_lora_blob",
        "arcc_llama2_lora_blob"],
}
EXTRA = {"cifar100_vitb16_laplace": ["cifar100_vitb16_adamw/"]}   # the Laplace posterior's mean network
# Models whose code base keeps its own checkpoints (src/cvp/pipeline/config.py: sibling folders of this directory):
# model id -> (folder of the seed's files, with {seed}); the BEiT-3 parameter-name maps stay in checkpoints/
PRODUCER = {
    "nlvr2_beit3_ivon": "../unilm_ivon/beit3/checkpoints/b3b_nlvr2_arm15_ivon2_seed{seed}",
    "obqa_llama2_lora_ivon": "../ivon-lora/out/ivon_openbookqa/{seed}/10000",
    "arcc_llama2_lora_ivon": "../ivon-lora/out/ivon_ARC-Challenge/{seed}/10000",
    "obqa_llama2_lora_blob": "../bayesian-peft/checkpoints/blob/meta-llama/Llama-2-7b-hf/obqa/blob-obqa-seed{seed}",
    "arcc_llama2_lora_blob": "../bayesian-peft/checkpoints/blob/meta-llama/Llama-2-7b-hf/ARC-Challenge/"
        "blob-ARC-Challenge-seed{seed}",
}


def target(model: str, path: str) -> Path:
    """Where the Hub file `path` of `model` goes, relative to this directory."""
    top, rest = path.split("/", 1)
    if top in ("reports", "fits"):
        return Path("results") / rest
    if model in PRODUCER and rest.startswith("seed"):
        seed, name = rest.split("/", 1)
        return Path(PRODUCER[model].format(seed=seed.removeprefix("seed"))) / name
    return Path("checkpoints") / path


def files(api: HfApi, repo: str, model: str) -> list:
    """The Hub files of `model` in `repo`."""
    if model in CNNS:
        dataset, arch = model.split("_")[:2]
        prefixes = [f"ivon_cnn/{dataset}/ivon/{arch}/"]
    else:
        prefixes = [f"{model}/", *EXTRA.get(model, [])]
    prefixes += [f"reports/{model}/", f"fits/{model}/"]
    return [f for f in api.list_repo_files(f"{OWNER}/{repo}") if f.startswith(tuple(prefixes))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", help="model ids, or all")
    parser.add_argument("--dry_run", action="store_true", help="list the files and their places only")
    args = parser.parse_args()
    owner = {m: repo for repo, models in REPOS.items() for m in models}
    if not args.models:
        for repo, models in REPOS.items():
            print(f"{OWNER}/{repo}: {', '.join(models)}")
        return
    models = list(owner) if args.models == ["all"] else args.models
    unknown = [m for m in models if m not in owner]
    if unknown:
        raise SystemExit(f"unknown model ids: {', '.join(unknown)}")
    api, stage = HfApi(), REPO / STAGE
    for model in models:
        repo = owner[model]
        for path in files(api, repo, model):
            dst = REPO / target(model, path)
            if dst.exists():
                continue
            print(f"{OWNER}/{repo}: {path} -> {dst.relative_to(REPO, walk_up=True)}", flush=True)
            if args.dry_run:
                continue
            got = hf_hub_download(f"{OWNER}/{repo}", path, local_dir=stage)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(got, dst)
    if stage.exists():
        shutil.rmtree(stage)


if __name__ == "__main__":
    main()
