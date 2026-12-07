"""The pipeline's one driver: capture, fit and score any methods (cvp.pipeline.methods) of any model.

--steps capture runs capture's default steps; --steps fit saves each method's fit beside the report (or in --fit_dir);
--steps score (cvp.pipeline.score) writes the report that --report names ("rescore" by default; "report" is the report the tables read).

    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --methods paper --steps capture fit score
    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --methods paper --steps score --dry_run
    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 1 --methods abl --report abl
    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --view ood:svhn --steps capture score
    uv run -m cvp.pipeline.run --models imagenet_resnet50_ivon --seeds 0 --steps score --gpus 2   # torchrun, 2 GPUs
"""
import subprocess
import sys
import time
from pathlib import Path

import torch

from cvp.pipeline import capture, cli, methods as M, ported, score as SC, tolerance as TOL, views
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.config import REPO
from cvp.pipeline.methods import base as B
from cvp.pipeline.methods.mc import MCMethod
from cvp.sampling import ddp

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

REPORT_NAME = "rescore"      # <name>_seed<N>.json beside the report (--report); "report" = THE report the tables read
METHODS     = ("paper",)     # method names or groups (--methods)
ADOPT       = ("map_T", "cvp", "streamlining")   # --adopt without --methods
STEPS       = ("fit", "score")   # --steps: capture / fit / score

# ══════════════════════════════════════════════════════════════════════════════

SCORE_NEEDS = ("test_ref", "curve", "draws")


# ── fit ──────────────────────────────────────────────────────────────────────

def fit(ad: ModelAdapter, seed: int, dev, methods, dry: bool) -> None:
    for method in methods:
        if not method.fitted or SC.stored(ad, method):
            continue
        if dry:
            dest = B.fit_path(ad, seed, method.fit_name(ad, seed))
            print(f"  {ad.model} seed {seed} {method.name:16s} fit: {'exists' if dest.exists() else 'to fit'} ({dest})",
                flush=True)
            continue
        rec = method.fit(ad, seed, dev)
        if rec is not None:   # its file name after the fit (a cap-rule refit: twin.py)
            dest = B.fit_path(ad, seed, method.fit_name(ad, seed))
            cli.save_pt(dest, rec)
            print(f"  -> {dest}", flush=True)


# ── driver ───────────────────────────────────────────────────────────────────

def capture_step(ad: ModelAdapter, seed: int, dev, dry: bool) -> None:
    """capture's default steps (capture.run_steps; files that exist are kept); an adapter without a capture step is
    told and skipped."""
    if not ad.capture_steps:
        print(f"  {ad.model} seed {seed}: no capture step (see its adapter)", flush=True)
    else:
        capture.run_steps(ad, seed, capture.STEPS, dev, dry=dry)


def elsewhere(todo: list, module: str = "cvp.pipeline.run") -> list:
    """The units of a model that loads only in its own venv (ad.venv: the LLMs) run in that venv, this command (of
    `module`) re-executed there for those models (adapters/llm.venv_command), one subprocess per venv; the rest stay
    here."""
    from cvp.pipeline.adapters import llm
    groups = {}
    for ad, _ in todo:
        if ad.venv is not None and not llm.own_venv(ad.venv):
            groups.setdefault(ad.venv, {})[ad.model] = ad
    for venv, ads in groups.items():
        print(f"\n##### {list(ads)}: this command in {venv}", flush=True)
        cmd, env = llm.venv_command(next(iter(ads.values())), [*sys.argv[1:], "--models", *ads], module)
        subprocess.run(cmd, env=env, check=True)
    return [(ad, seed) for ad, seed in todo if ad.venv not in groups]


def main() -> None:
    p = cli.parser(__doc__)
    p.add_argument("--methods", nargs="+", default=None, help="method names or groups (cvp.pipeline.methods); default "
        "METHODS, with --adopt ADOPT")
    p.add_argument("--steps", nargs="+", default=list(STEPS), choices=("capture", "fit", "score"))
    p.add_argument("--report", default=REPORT_NAME, help="the report name: <name>_seed<N>.json (report = THE report)")
    p.add_argument("--fit_dir", default=None, help="fit files here instead of beside the report (a verification refit)")
    p.add_argument("--resume", action="store_true", help="a killed long fit continues from its last checkpoint")
    p.add_argument("--adopt", action="store_true", help="CPU: save the fit behind each paper row of the stored report "
        "under the method's fit-file name")
    p.add_argument("--dry_run", action="store_true", help="CPU: print the plan, compute nothing")
    p.add_argument("--regime", choices=TOL.REGIMES, help="the repro check's regime (tolerance); default: from the GPU "
        "types")
    p.add_argument("--view", default=None, help="every step on a view of each model, KIND:ARG (cvp.pipeline.views, "
        "e.g. ood:svhn)")
    p.add_argument("--gpus", type=int, default=1, help="processes under torchrun, one GPU each: the capture and score "
        "steps split their batches")
    args = p.parse_args()
    if args.gpus > 1 and ("fit" in args.steps or args.adopt or args.dry_run):
        p.error("--gpus N runs the capture and score steps only: not with --steps fit, --adopt or --dry_run")
    B.RESUME = args.resume
    if args.fit_dir is not None:
        B.FIT_DIR = Path(args.fit_dir) if Path(args.fit_dir).is_absolute() else REPO / args.fit_dir
        B.FIT_DIR.mkdir(parents=True, exist_ok=True)
    todo = cli.units(args)
    if args.view is not None:
        viewed = {ad.model: views.apply(ad, args.view) for ad, _ in todo}
        todo = [(viewed[ad.model], seed) for ad, seed in todo]
    if cli.multi_gpu(args.gpus, todo, "cvp.pipeline.run"):
        return
    todo = elsewhere(todo)
    if args.adopt:
        gaps = cli.preflight(args, todo, lambda ad, seed: cli.missing(ad, seed, ["report"]))
        for ad, seed in todo:
            if (ad.model, seed) not in gaps:
                ported.adopt(ad, seed, args.methods or ADOPT)
        cli.skip_summary(gaps)
        return
    dev = torch.device("cpu") if args.dry_run else cli.require_exact_fp32()
    methods = {ad.model: M.resolve(args.methods or METHODS, ad) for ad, _ in todo}
    for ad, _ in todo:
        if not views.labelled(ad) and any(isinstance(a, MCMethod) for a in methods[ad.model]):
            raise SystemExit(f"{ad.model}: the unlabelled view {ad.view.name} scores no MC methods")
    roles = lambda ad: ["network"] if "capture" in args.steps else [r for a in methods[ad.model] for r in a.needs] * \
        ("fit" in args.steps) + list(SCORE_NEEDS) * ("score" in args.steps)
    gaps = cli.preflight(args, todo, lambda ad, seed: cli.missing(ad, seed, roles(ad)))
    t0 = time.time()
    for k, (ad, seed) in enumerate(todo):
        if (ad.model, seed) in gaps:
            print(f"[{k + 1}/{len(todo)}] {ad.model} seed {seed}: skipped, no {gaps[ad.model, seed]}", flush=True)
            continue
        print(f"\n##### [{k + 1}/{len(todo)}] {ad.model} seed {seed} {[a.name for a in methods[ad.model]]} "
            f"[{(time.time() - t0) / 60:.1f} min elapsed]", flush=True)
        if "capture" in args.steps:
            capture_step(ad, seed, dev, args.dry_run)
        if "fit" in args.steps:
            fit(ad, seed, dev, methods[ad.model], args.dry_run)
        if "score" in args.steps:
            SC.score(ad, seed, dev, methods[ad.model], views.report_name(ad, args.report), args.dry_run, args.regime)
        ddp.barrier()   # rank 0's files are written before any process reads them
    cli.skip_summary(gaps)
    ddp.shutdown()


if __name__ == "__main__":
    main()
