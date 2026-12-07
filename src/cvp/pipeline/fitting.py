"""The fitting machinery the pipeline calls; each name exists once, here.

calibrate (Adam, holdout early stopping, best state restored) with CalibConfig and its helpers; count_temperatures;
scale_var (T scales the standard deviation); the lr ladder (ladder_round, ladder_step: the rounded 1 / 3 x 10^n
rungs); the fit constants (epoch caps, lr grid, early-stopping schedule, LoRA rank); Teacher and teacher_ce; the
scalar L-BFGS fit and MAP + VS's L-BFGS settings; grid_fit, the lr grid of the twin and student methods. A script that
changes a constant at run time sets it on this module (cvp.pipeline.fitting.ES_EVERY = ...), because the functions
read this module's globals.
"""
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import TensorDataset


@dataclass
class CalibConfig:
    device: str
    lr: float
    n_epochs: int
    accum_batches: int = 1
    es_patience: int = 0            # >0 enables early stopping on a held-out split (needs es_loader)
    es_min_rel_improve: float = 1e-3        # a check resets patience only if it beats the best by this fraction
    es_offset: float = 0.0          # ... of (holdout - es_offset): 0 (the paper rule: of the holdout loss), or the
                                    # target's holdout entropy (the KL rule: of the KL part of a teacher CE)
                                    # (a stalled objective stops); any improvement is still kept
    es_every_examples: int | None = None   # also check the holdout every this many fit examples
                                    # (patience counts checks); None = at epoch ends only
    sched_patience: int | None = 1  # ReduceLROnPlateau patience; None = constant LR (no scheduler)
    warmup_steps: int = 0           # >0: the lr ramps linearly from 0 over this many optimizer steps (off by default;
                                    # the lr-robustness check of the LoRA student)
    grad_clip: float | None = None  # clip the gradient norm of the trainable parameters to this before each step
    max_steps: int | None = None    # stop after this many optimizer steps; it replaces n_epochs (the loop runs
                                    # ceil(max_steps / steps per epoch) epochs, the last one cut at the cap)
    verbose: bool = True
    checkpoint: Path | None = None   # a long fit's stem: <stem>.best.pt and <stem>.last.pt, rewritten at every holdout
    #   check and removed when the fit ends; None: none (the fast fits on cached logits)
    resume: bool = False            # continue from <stem>.last.pt where it exists
    beat: float | None = None       # a grid rung: the best holdout of the grid so far; the fit stops once it trails it
    #   by more than CANNOT_WIN_MARGIN after CANNOT_WIN_CHECKS checks (it cannot win); None: no such stop


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _fmt_time(s: float) -> str:
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _raw(model: nn.Module) -> nn.Module:
    """The calibration model under torch.compile's wrapper and a wrapper that holds it as .model."""
    raw = getattr(model, "_orig_mod", model)
    return raw if hasattr(raw, "log_T") or not hasattr(raw, "model") else raw.model


def _converted(raw: nn.Module) -> bool:
    from cvp.pipeline.convert import ConvertedTwin
    return isinstance(raw, ConvertedTwin)


def _t_str(model: nn.Module) -> str:
    raw = _raw(model)
    if _converted(raw) or hasattr(raw, 'log_T_vec'):
        # Per-CHANNEL temperatures (the label-free capacity experiment): raw.log_T is
        # the frozen scalar placeholder, so reading it would print 1.00 forever. Show
        # the per-position MEAN, plus the spread that only a vector T can develop.
        scaled = ([m.log_T.detach().exp() for m in raw.positions()] if _converted(raw)
            else [(q * raw._mask[i]).exp() for i, q in enumerate(raw.log_T_vec)])
        per_pos = torch.stack([s.mean() for s in scaled])
        allT = torch.cat([s.flatten() for s in scaled])
        vals = "  ".join(f"{v:.2f}" for v in per_pos.tolist())
        return f"T(pos-mean)=[{vals}]  mean={allT.mean():.4f}  sd={allT.std():.4f}"
    T = raw.log_T.exp()
    if hasattr(raw, '_mask'):
        T = T[raw._mask.bool()]
    if T.numel() == 1:
        base = f"T={T.item():.4f}"
    elif T.ndim == 2:
        # per-sub-block: shape (n_blocks, 2) — columns are [attn, ffn]
        base = (f"T_attn=[{T[:,0].mean():.4f}]  T_ffn=[{T[:,1].mean():.4f}]  "
                f"mean={T.mean():.4f}")
    else:
        vals = "  ".join(f"{t:.2f}" for t in T.tolist())
        base = f"T=[{vals}]  mean={T.mean():.4f}"
    if hasattr(raw, 'log_T_pooler'):
        base += f"  T_pooler={raw.log_T_pooler.exp().item():.4f}"
    if hasattr(raw, 'log_T_logit'):
        base += f"  T_logit={raw.log_T_logit.exp().item():.4f}"
    if hasattr(raw, 'log_T_post') and raw.log_T_post.requires_grad:
        T_post = raw.log_T_post.exp()
        if hasattr(raw, '_mask_post'):
            T_post = T_post[raw._mask_post.bool()]
        base += f"  T_post=[mean={T_post.mean():.4f}]"
    if hasattr(raw, 'log_T_res') and raw.log_T_res.requires_grad:
        T_res = raw.log_T_res.exp()
        if hasattr(raw, '_mask_res'):
            T_res = T_res[raw._mask_res.bool()]
        base += f"  T_res=[mean={T_res.mean():.4f}]"
    return base


def objective(fn: Callable, fitted: str, short: str, long: str) -> Callable:
    """fn (a calibrate() loss) with the names calibrate() prints: what it fits, the loss's short and long name."""
    fn.fitted, fn.display_name, fn.objective = fitted, short, long
    return fn


def teacher_ce_names(head: str) -> tuple[str, str]:
    """(short, long) name of the soft-target loss to the teacher of a head, for objective()."""
    ce = "per-answer BCE" if head == "sigmoid" else "cross-entropy"
    return "CE", f"the {ce} to the teacher's predictions (the KL to the teacher plus a constant)"


def _calib_line(model, epoch, n_epochs, avg_nll, lr, elapsed, eta, es_nll=None, loss_name: str = "loss") -> str:
    """One epoch's progress line; loss_name names the fitted loss (a KL to MC for the label-free methods)."""
    es_str  = f"  hold{loss_name}={es_nll:.4f}" if es_nll is not None else ""
    return (
        f"  epoch {epoch+1:2d}/{n_epochs}"
        f"  {loss_name}={avg_nll:.4f}{es_str}  lr={lr:.2e}  {_t_str(model)}"
        f"  [{_fmt_time(elapsed)}<{_fmt_time(eta)}]"
    )


@torch.no_grad()
def _holdout_nll(model: nn.Module, loader, nll_fn: Callable, device: str) -> float:
    """Mean NLL over the early-stopping holdout split (no grad, no parameter update)."""
    total, n = 0.0, 0
    for batch in loader:
        torch.compiler.cudagraph_mark_step_begin()
        total += nll_fn(model, batch).item()
        n += 1
    if dist.is_initialized() and dist.get_world_size() > 1:
        acc = torch.tensor([total, float(n)], device=device)
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        total, n = acc[0].item(), acc[1].item()
    return total / n


def count_temperatures(raw_model) -> int:
    """Trainable temperature count of an (uncompiled) calibration model, masked-off positions excluded."""
    if _converted(raw_model):
        return raw_model.n_temperatures()
    mask = getattr(raw_model, '_mask', None)
    n_params = int(mask.sum().item()) if mask is not None else sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if hasattr(raw_model, 'log_T_vec'):
        # The mask counts POSITIONS; a per-channel T has one parameter per unit. Every
        # log_T_vec entry carries requires_grad, but a masked-off position is multiplied by 0
        # in the T property, so it holds T = 1 and takes no gradient — summing numel() over the
        # list would report those dead units as trainable. n_temperatures() applies the mask.
        n_params = raw_model.n_temperatures()
    # a per-channel model's n_temperatures() already spans its post and residual vectors
    if hasattr(raw_model, 'log_T_post') and raw_model.log_T_post.requires_grad and not hasattr(raw_model, 'log_T_vec'):
        mask_post = getattr(raw_model, '_mask_post', None)
        n_params += int(mask_post.sum().item()) if mask_post is not None else raw_model.log_T_post.numel()
    if hasattr(raw_model, 'log_T_res') and raw_model.log_T_res.requires_grad and not hasattr(raw_model, 'log_T_vec'):
        mask_res = getattr(raw_model, '_mask_res', None)
        n_params += int(mask_res.sum().item()) if mask_res is not None else raw_model.log_T_res.numel()
    if hasattr(raw_model, 'log_T_out') and raw_model.log_T_out.requires_grad and not hasattr(raw_model, 'log_T_vec'):
        n_params += int(raw_model._mask_out.sum().item())
    return n_params


def calibrate(
    model: nn.Module,
    loader,
    nll_fn: Callable,
    cfg: CalibConfig,
    warmup_input: torch.Tensor | None = None,
    es_loader=None,
) -> dict | None:
    """Fit the temperatures. Returns the early-stopping record (None when disabled)."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=cfg.lr)
    model.eval()
    if warmup_input is not None:
        # Compile both grad modes upfront. cudagraph_mark_step_begin() is required
        # before every model invocation with reduce-overhead, including warmup, to
        # keep the CUDA graph generation counters consistent and prevent the
        # "tensor output overwritten by subsequent run" error during backward.
        torch.compiler.cudagraph_mark_step_begin()
        model(warmup_input)          # grad mode → training CUDA graph
        torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            model(warmup_input)      # no_grad mode → eval CUDA graph
        torch.cuda.synchronize()

    raw_model = _raw(model)
    n_params = count_temperatures(raw_model)
    loss_name = getattr(nll_fn, "display_name", "loss")
    if rank == 0 and cfg.verbose:
        print(f"  Fitting {n_params} {getattr(nll_fn, 'fitted', 'parameters')}; objective: "
            f"{getattr(nll_fn, 'objective', 'the loss')}, early stopping on its holdout value")

    t_calib = time.perf_counter()
    n_batches = len(loader)
    n_epochs = cfg.n_epochs if cfg.max_steps is None else math.ceil(cfg.max_steps / math.ceil(n_batches /
        cfg.accum_batches))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=cfg.sched_patience, min_lr=cfg.lr * 0.01,
    ) if cfg.sched_patience is not None else None
    # Early stopping: monitor NLL on a held-out split instead of the calibration NLL.
    # The scheduler follows the same quantity, so LR decay and stopping agree.
    early_stop = es_loader is not None and cfg.es_patience > 0
    best_nll, best_state, n_bad = float("inf"), None, 0
    ref_nll = float("inf")                 # patience reference: the best as of the last real (> min_rel) improvement
    best_epoch = stopped_epoch = 0
    n_checks = 0
    cannot_win = False
    # Step-granular early stopping: a large fit set overfits INSIDE its first
    # epoch (per-channel fits on 8-17k images had their best holdout after epoch 1 and were
    # already rising at epoch 2), which epoch-end checks cannot see. With es_every_examples the
    # holdout is also checked every that many fit examples; patience counts checks.
    check_every = None
    if early_stop and cfg.es_every_examples:
        bs = getattr(loader, "batch_size", None)
        if not bs:
            raise ValueError("es_every_examples needs a loader that exposes batch_size")
        check_every = max(1, math.ceil(cfg.es_every_examples / (bs * cfg.accum_batches)))
    # ...and an epoch SHORTER than that is not a check: at N = 100 an epoch is one optimiser step, so epoch-end
    # checks would make patience (and the plateau scheduler) count single steps and stop fits that have not
    # started. The holdout is then checked, and the scheduler stepped, every check_epochs epochs, so patience always
    # spans ~es_every_examples; an epoch of >= es_every/2 examples keeps check_epochs = 1.
    check_epochs = max(1, cfg.es_every_examples // (bs * n_batches)) if check_every else 1

    ckpt = {k: Path(f"{cfg.checkpoint}.{k}.pt") for k in ("best", "last")} if cfg.checkpoint is not None else None
    start_epoch = 0
    if ckpt is not None and cfg.resume and ckpt["last"].exists():   # from the start of the last check's epoch
        last = torch.load(ckpt["last"], map_location=cfg.device, weights_only=False)
        for p, v in zip(trainable, last["params"]):
            p.data.copy_(v)
        opt.load_state_dict(last["opt"])
        if sched is not None:
            sched.load_state_dict(last["sched"])
        best_state = last["best_state"]
        best_nll, ref_nll, n_bad, best_epoch, n_checks = (last[k] for k in
            ("best_nll", "ref_nll", "n_bad", "best_epoch", "n_checks"))
        start_epoch = int(last["at_epoch"])
        if rank == 0 and cfg.verbose:
            print(f"  resumed from {ckpt['last'].name}: check {n_checks} at epoch {last['at_epoch']:g}, "
                f"best holdout {loss_name}={best_nll:.4f}")

    def es_check(monitored: float, at_epoch: float) -> bool:
        """Record one holdout check (and rewrite the checkpoints); True once patience is exhausted."""
        nonlocal best_nll, best_state, n_bad, best_epoch, n_checks, ref_nll, cannot_win
        n_checks += 1
        improved = monitored < best_nll - 1e-6
        if improved:
            best_nll, best_epoch = monitored, at_epoch
            best_state = [p.detach().clone() for p in trainable]
        if monitored - cfg.es_offset < (ref_nll - cfg.es_offset) * (1 - cfg.es_min_rel_improve):
            ref_nll, n_bad = monitored, 0
        else:
            n_bad += 1
        if cfg.beat is not None and n_checks >= CANNOT_WIN_CHECKS \
                and best_nll - cfg.beat > CANNOT_WIN_MARGIN * abs(cfg.beat):
            cannot_win = True
        if ckpt is not None and rank == 0:
            if improved:
                _save_atomic({"params": best_state, "best_nll": best_nll, "best_epoch": best_epoch}, ckpt["best"])
            _save_atomic({"params": [p.detach().clone() for p in trainable], "opt": opt.state_dict(),
                "sched": sched.state_dict() if sched is not None else None, "best_state": best_state,
                "best_nll": best_nll, "ref_nll": ref_nll, "n_bad": n_bad, "best_epoch": best_epoch,
                "n_checks": n_checks, "at_epoch": at_epoch}, ckpt["last"])
        if rank == 0 and cfg.verbose:
            print(f"    best holdout {loss_name}={best_nll:.4f} @epoch {best_epoch:g}  "
                f"no-improve {n_bad}/{cfg.es_patience}" + ("  (cannot win: stop)" if cannot_win else ""))
        return n_bad >= cfg.es_patience or cannot_win

    stop = False
    n_steps_total = 0                  # optimizer steps so far, for the warmup
    for epoch in range(start_epoch, n_epochs):
        t_epoch = time.perf_counter()
        epoch_nll = 0.0
        n_opt_steps = 0
        opt.zero_grad()

        for step, batch in enumerate(loader):
            torch.compiler.cudagraph_mark_step_begin()
            nll = nll_fn(model, batch)
            loss = nll / cfg.accum_batches
            loss.backward()
            if dist.is_initialized() and dist.get_world_size() > 1:
                for p in trainable:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            # One non-finite example is enough to make EVERY temperature nan: the nan
            # reaches each of them through the shared backward pass, and the fit then
            # runs its remaining epochs and saves a chance-accuracy method. Stop here and
            # say so, rather than averaging a nan into the epoch total.
            nll_value = nll.item()
            if not math.isfinite(nll_value):
                raise FloatingPointError(
                    f"calibration NLL is {nll_value} at epoch {epoch + 1}, step {step + 1} "
                    f"of {n_batches}: some example propagated a non-finite variance. "
                    "Fix the propagation for that input; do not average it away.")
            epoch_nll += nll_value

            if (step + 1) % cfg.accum_batches == 0 or step == n_batches - 1:
                if cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
                if cfg.warmup_steps > 0 and n_steps_total < cfg.warmup_steps:   # scale this step's lr only
                    base = [g["lr"] for g in opt.param_groups]
                    for g in opt.param_groups:
                        g["lr"] *= (n_steps_total + 1) / cfg.warmup_steps
                    opt.step()
                    for g, lr0 in zip(opt.param_groups, base):
                        g["lr"] = lr0
                else:
                    opt.step()
                opt.zero_grad()
                n_opt_steps += 1
                n_steps_total += 1
                if check_every and step != n_batches - 1 and n_opt_steps % check_every == 0:
                    at = epoch + (step + 1) / n_batches
                    if rank == 0 and cfg.verbose:
                        print(f"    holdout check @epoch {at:.2f}")
                    if es_check(_holdout_nll(model, es_loader, nll_fn, cfg.device), round(at, 2)):
                        stopped_epoch, stop = round(at, 2), True
                        break
                if cfg.max_steps is not None and n_steps_total >= cfg.max_steps:
                    break   # the step cap, inside the last epoch: its holdout check follows
        if stop:
            if rank == 0 and cfg.verbose:
                print(f"  early stop inside epoch {epoch + 1}/{n_epochs} — "
                    f"restoring best (epoch {best_epoch:g}, holdout {loss_name}={best_nll:.4f})")
            break

        if (epoch + 1) % check_epochs and epoch + 1 < n_epochs:
            continue
        epoch_avg = epoch_nll / n_batches
        monitored = _holdout_nll(model, es_loader, nll_fn, cfg.device) if early_stop else epoch_avg
        if sched is not None:
            sched.step(monitored)
        if rank == 0 and cfg.verbose:
            elapsed = time.perf_counter() - t_calib
            eta     = (time.perf_counter() - t_epoch) * (n_epochs - epoch - 1)
            print(_calib_line(
                model, epoch, n_epochs,
                epoch_avg,
                opt.param_groups[0]["lr"], elapsed, eta,
                es_nll=monitored if early_stop else None,
                loss_name=loss_name,
            ))
        if not early_stop:
            continue
        stopped_epoch = epoch + 1
        if es_check(monitored, epoch + 1):
            if rank == 0 and cfg.verbose:
                print(f"  early stop after epoch {stopped_epoch}/{n_epochs} — "
                    f"restoring best (epoch {best_epoch:g}, holdout {loss_name}={best_nll:.4f})")
            break
    if not early_stop:
        return None
    if best_state is not None:
        for p, b in zip(trainable, best_state):
            p.data.copy_(b)
    if ckpt is not None and rank == 0:   # the fit file holds the best state from here on
        for f in ckpt.values():
            f.unlink(missing_ok=True)
    steps = {} if cfg.max_steps is None else {"max_steps": cfg.max_steps, "steps": n_steps_total}
    return {
        "best_epoch":       best_epoch,
        "stopped_epoch":    stopped_epoch,
        "max_epochs":       n_epochs,
        "hit_epoch_cap":    stopped_epoch >= n_epochs,
        "best_holdout_nll": round(best_nll, 6),
        "es_every_examples": cfg.es_every_examples,
        "es_min_rel_improve": cfg.es_min_rel_improve,
        "es_offset":        cfg.es_offset,
        "es_checks":        n_checks,
    } | steps | ({"stopped_cannot_win": True} if cannot_win else {})


def scale_var(var: torch.Tensor, T) -> torch.Tensor:
    """T scales the STANDARD DEVIATION linearly: sigma -> T*sigma, so var -> T²*var.

    The single scaling convention across the repo — it matches
    mc_temp's posterior tempering (`sigma -> alpha*sigma`), so a temperature and a
    tempering alpha mean the same thing.
    """
    return var * T ** 2


def ladder_round(x: float) -> float:
    """The rung (1 or 3 x 10^n) nearest to x in log space."""
    e = math.floor(math.log10(x))
    rungs = [1 * 10.0 ** e, 3 * 10.0 ** e, 10 * 10.0 ** e]
    return float(f"{min(rungs, key=lambda r: abs(math.log(r / x))):.1g}")


def ladder_step(x: float, k: int) -> float:
    """k rungs above (k > 0) or below (k < 0) the rung nearest to x."""
    r = ladder_round(x)
    e, m = math.floor(math.log10(r) + 1e-9), round(r / 10.0 ** math.floor(math.log10(r) + 1e-9))
    i = 2 * e + (1 if m == 3 else 0) + k             # rung index: 10^e -> 2e, 3 x 10^e -> 2e + 1
    return float(f"{(3 if i % 2 else 1) * 10.0 ** (i // 2):.1g}")


WARMUP_STEPS  = 0                     # 0 (the paper's fits) / >0: linear lr warmup over this many steps (the student
GRAD_CLIP     = None                  # check of the lr probe) / None or a gradient-norm clip

LORA_LRS      = (3e-5, 1e-4, 3e-4, 1e-3)   # bdk; ledd grids the same values (1e-4: ResNet-50's LoRA lr)

HEAD_LR_MULT  = 10.0                  # ledd: the log-variance head's lr / the LoRA lr (ResNet-50: 1e-3 / 1e-4)
RANK          = 16                    # LoRA rank (a conv narrower than RANK gets its own width)

TEMP_EPOCHS   = 50                    # epoch caps (early stopping fires first)
LORA_EPOCHS   = 300

LOGIT_BATCH   = 256                   # sl_logit on cached logits
ES_EVERY      = 10000                 # holdout check every this many fit examples
ES_PATIENCE   = 5
CANNOT_WIN_CHECKS = 2 * ES_PATIENCE   # a grid rung may stop as a loser only after this many holdout checks
CANNOT_WIN_MARGIN = 0.25             # ... and only while its best holdout trails the grid's best by more than this
#   (relative; Proxy-EnD2's loss can be negative, hence |best|)
GRID_BEST: float | None = None       # set by _fit_lr while a seed-0 grid rung fits: the grid's best holdout so far

MAX_EXTEND    = 4                     # seed 0: grid steps added past an edge winner (0 = fixed grids)


class LogitT(nn.Module):
    """The one trainable scalar of a logit-only fit (_t_str prints its log_T)."""

    def __init__(self):
        super().__init__()
        self.log_T = nn.Parameter(torch.zeros(1))


class ScaledLinear(nn.Module):
    """y = c * (W' x + b'), W' = W / c: Adam's steps on W' move W by c x lr, so the head trains at c x the LoRA lr
    inside calibrate()'s single-lr optimiser."""

    def __init__(self, lin: nn.Linear, c: float):
        super().__init__()
        self.c = c
        self.weight = nn.Parameter(lin.weight.detach() / c)
        self.bias = nn.Parameter(lin.bias.detach() / c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c * F.linear(x, self.weight, self.bias)


def cfg_for(lr: float, epochs: int, dev, sched: bool, accum: int, check_every: int | None | str = "ES_EVERY",
        max_steps: int | None = None, checkpoint: Path | None = None, resume: bool = False,
        es_offset: float = 0.0) -> CalibConfig:
    """The pipeline's CalibConfig: Adam at lr, the plateau schedule when sched, early stopping (ES_PATIENCE) with a
    holdout check every check_every fit examples (None: at epoch ends only; "ES_EVERY": this module's ES_EVERY at
    call time), the epoch cap, or the optimizer-step cap max_steps in its place; checkpoint / resume and es_offset (the
    stop rule's zero) as in CalibConfig."""
    return CalibConfig(device=str(dev), lr=lr, n_epochs=epochs, accum_batches=accum, es_patience=ES_PATIENCE,
        es_every_examples=ES_EVERY if check_every == "ES_EVERY" else check_every,
        sched_patience=1 if sched else None, warmup_steps=WARMUP_STEPS, grad_clip=GRAD_CLIP,
        max_steps=max_steps, checkpoint=checkpoint, resume=resume, beat=GRID_BEST, es_offset=es_offset)


def student_state(net: nn.Module, method: str) -> dict:
    """The trained parameters: the LoRA adapters and the student head."""
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if ".lora_" in k or ".student_" in k}


def cache_logits(twin, ld, dev) -> TensorDataset:
    """The twin's T = 1 logit (mean, var) of every image of `ld`, with its id."""
    ms, vs, qs = [], [], []
    with torch.no_grad():
        for x, _, q in ld:
            pair = twin(x.to(dev))
            ms.append(pair.mean.cpu()); vs.append(pair.var.cpu()); qs.append(q)
    return TensorDataset(torch.cat(ms), torch.cat(vs), torch.cat(qs))


def _edge_step(lrs: list, lr: float) -> float | None:
    """The next rung of the rounded ladder (1 or 3 x 10^n) past the grid edge on the side where the winner
    `lr` has fewer than two fitted rungs, or None once it has two on each side (a winner counts only
    with two non-improving rungs on each side)."""
    if len(lrs) < 2:
        return None
    i = lrs.index(lr)
    if i < 2:
        return ladder_step(lrs[0], -1)
    if len(lrs) - 1 - i < 2:
        return ladder_step(lrs[-1], 1)
    return None


class Teacher:
    """The train-image MC predictive, looked up by image id (= row: the capture covers every train image in order)."""

    def __init__(self, path: Path, device: torch.device):
        with np.load(path) as z:
            if not np.array_equal(z["question_id"], np.arange(len(z["question_id"]))):
                raise RuntimeError(f"{path}: ids are not the dataset order")
            self.probs = torch.as_tensor(z["probs"], dtype=torch.float32, device=device)
        self.path = path

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return self.probs[ids.to(self.probs.device)]


def teacher_ce(probs: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Soft-target CE to the teacher (the KL up to the teacher's entropy).

    A probability that underflowed to 0 in fp32 (a logit gap beyond ~104, RESISC45's last-2 model) gets its log floor
    -100 through a where, not as clamp(log 0 = -inf): there the clamp's zero gradient times log's 1/0 is 0 * inf =
    nan in backward. The forward is bitwise unchanged; the gradient of such an entry is 0, the clamped loss's own."""
    pos = probs > 0
    logp = torch.where(pos, torch.where(pos, probs, 1.0).log(), -100.0).clamp(min=-100)
    return -(m * logp).sum(-1).mean()


def tempered(p: torch.Tensor, T: float) -> torch.Tensor:
    """softmax(log(p) / T): the MAP predictive p at temperature T (log p = the logits up to a per-row constant)."""
    return torch.softmax(p.double().log() / T, -1).float()


LBFGS_ITERS = 200                                   # extra: L-BFGS iterations per scalar (strong-Wolfe line search)


def _fit_scalar(loss_of_log_t, dev: torch.device) -> tuple[float, float]:
    """(log s, loss at the optimum) of one scalar, L-BFGS from log s = 0."""
    log_t = torch.zeros((), requires_grad=True, device=dev)
    opt = torch.optim.LBFGS([log_t], lr=1.0, max_iter=LBFGS_ITERS, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_of_log_t(log_t)
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return log_t.item(), loss_of_log_t(log_t).item()


LBFGS_IT = 20000                      # MAP + VS: L-BFGS iterations (full batch, strong-Wolfe line search)
GRAD_TOL = 1e-10                      # L-BFGS stop: gradient norm


# ── the grid fit of the twin and student methods ────────────────────────────────

DIVERGED = 1e6   # |holdout loss| above this is a diverged fit (Proxy-EnD2's loss is unbounded below)


def diverged(rec: dict, best: float | None = None) -> bool:
    """A grid rung diverged: its best holdout is not finite, above DIVERGED in size, or (given the grid's best) above
    the best by more than |best| (twice the best for a positive loss)."""
    h = rec["best_holdout_nll"]
    return not math.isfinite(h) or abs(h) > DIVERGED or (best is not None and h - best > abs(best))


def winner(grid_rec: dict) -> float:
    """The lr of the lowest best holdout among the admissible rungs: not diverged, and below the lowest diverged rung.
    A rung diverges in itself (non-finite, beyond DIVERGED) or, above the best rung's lr, against the best of the
    finished rungs (the grid record; a rung still running is not in it). Sets each rung's "diverged"; raises when no
    rung is admissible."""
    lrs = sorted(grid_rec)
    fine = {lr: grid_rec[lr]["best_holdout_nll"] for lr in lrs if not diverged(grid_rec[lr])}
    top = min(fine, key=fine.get) if fine else None
    for lr in lrs:
        grid_rec[lr]["diverged"] = diverged(grid_rec[lr], fine[top] if top is not None and lr > top else None)
    bad = [i for i, lr in enumerate(lrs) if grid_rec[lr]["diverged"]]
    ok = [lr for i, lr in enumerate(lrs) if not grid_rec[lr]["diverged"] and (not bad or i < bad[0])]
    if not ok:
        raise RuntimeError(f"no admissible lr in {lrs}: diverged at {[lrs[i] for i in bad]}")
    return min(ok, key=lambda lr: grid_rec[lr]["best_holdout_nll"])


def _fit_lr(method, job: tuple, lr: float):
    """One lr into the grid record, from torch's generators at the seed (fresh_rng); its state."""
    global GRID_BEST
    from cvp.pipeline.methods.base import fresh_rng
    ad, seed, dev, teacher, data, grid_rec = job
    t0 = time.time()
    print(f"\n=== {ad.model} seed {seed} {method.name} lr {lr:g}", flush=True)
    done = [r["best_holdout_nll"] for r in grid_rec.values() if not r.get("diverged")]
    GRID_BEST = min(done) if done else None
    fresh_rng(seed)
    try:
        rec, state = method.fit_one(ad, lr, seed, dev, teacher, data)
    finally:
        GRID_BEST = None
    rec["seconds"], rec["torch_seed"] = round(time.time() - t0, 1), seed
    grid_rec[lr] = rec
    print(f"  {method.name} lr {lr:g}: holdout {rec['best_holdout_nll']:.5f} @epoch {rec['best_epoch']} (stopped "
        f"{rec['stopped_epoch']}, cap {rec['max_epochs']}), {rec['n_trainable']:,} trainable [{rec['seconds']:.0f}s]",
        flush=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    rec["diverged"] = diverged(rec)
    if rec["diverged"]:
        print(f"  {method.name} lr {lr:g}: diverged (holdout {rec['best_holdout_nll']:.3g}): never the winner, nor a "
            "rung less than two below it", flush=True)
    return state


@torch.no_grad()
def holdout_entropy(head: str, target, loader) -> float:
    """The mean over the holdout batches (as calibrate averages the holdout loss) of the target's mean entropy: the
    part of a soft-target CE that no fit can remove, the KL stop rule's zero."""
    from cvp.evaluation import heads
    return sum(heads.entropy(head, target(b[-1])).mean().item() for b in loader) / len(loader)


def grid_fit(method, ad, seed: int, dev) -> dict | None:
    """The fit of one (method, seed): a fixed lr (method.lr) or the seed-0 grid method.lrs with up to MAX_EXTEND
    ladder steps past an edge winner (seed 0 resumes an edge winner of its file), later seeds at the seed-0 winner;
    every rung from torch's generators at the seed; the winner among the admissible rungs (winner); None when the
    file exists. The method gives lr, rules, rank, cap(ad), data(ad, seed, dev), fit_one(...),
    protocol(ad), check_prev(prev)."""
    from cvp.pipeline import provenance as PV, tolerance as TOL
    from cvp.pipeline.adapters.base import HOLDOUT, SPLIT_SEED
    from cvp.pipeline.config import noise_tag
    from cvp.pipeline.methods.base import SUBSET_SEED, fit_path, fit_target, load_fit
    method.check_head(ad, "fit")
    ad = method.adapter(ad)
    prev = load_fit(ad, seed, method.fit_name(ad, seed))
    method.check_prev(prev)
    if (why := method.other_protocol(ad, seed, prev)) is not None:
        raise RuntimeError(f"{ad.model} seed {seed} {why}: move it aside before the fit")
    fixed = method.lr   # without a fixed lr every method grids on seed 0, a budget method (_n<N>) at its own N
    if fixed is None and method.stop != "paper":   # the KL stop rule: the lr of the paper rule's fit, no new grid
        first = load_fit(ad, seed, method.paper_stop().fit_name(ad, seed))
        if first is None:
            raise FileNotFoundError(f"{ad.model} seed {seed} {method.name}: fit {method.paper_stop().name} first")
        fixed = first["lr"]
    grid_method = fixed is None
    if prev is not None and not (grid_method and seed == 0 and prev.get("extensions", 0) < MAX_EXTEND
            and _edge_step(sorted(prev["grid"]), prev["lr"]) is not None):
        print(f"{ad.model} {method.name} seed {seed}: {fit_path(ad, seed, method.fit_name(ad, seed)).name} exists, "
            "skipping", flush=True)
        return None
    teacher = fit_target(method, ad, seed, dev)
    if not grid_method:
        grid = (fixed,)
    elif seed == 0:
        grid = method.lrs
    else:
        grid = (load_fit(ad, 0, method.fit_name(ad, 0))["lr"],)
    data = method.data(ad, seed, dev)
    method.es_offset = 0.0 if method.stop == "paper" else holdout_entropy(ad.head, teacher, data[1])
    grid_rec, states = ({}, {}) if prev is None else (dict(prev["grid"]), {prev["lr"]: prev["state"]})
    extensions = 0 if prev is None else prev.get("extensions", 0)
    job = (ad, seed, dev, teacher, data, grid_rec)
    for lr in grid:
        if lr not in grid_rec:
            states[lr] = _fit_lr(method, job, lr)
    while (grid_method and seed == 0 and extensions < MAX_EXTEND
            and (nxt := _edge_step(sorted(grid_rec), winner(grid_rec))) is not None):
        print(f"  {method.name}: winner lr {winner(grid_rec):g} on the grid edge -> extending to lr {nxt:g}",
            flush=True)
        states[nxt] = _fit_lr(method, job, nxt)
        extensions += 1
    lr = winner(grid_rec)
    edge = grid_method and _edge_step(sorted(grid_rec), lr) is not None
    flags = [f for f, on in (("lr at grid edge", edge), ("best at first check", grid_rec[lr]["best_at_first_check"]),
        ("hit epoch cap", grid_rec[lr]["hit_epoch_cap"])) if on]
    print(f"  {method.name} seed {seed}: winner lr {lr:g}{'  WARNING: ' + ', '.join(flags) if flags else ''}",
        flush=True)
    budget = {} if method.fit_n is None else {"size": method.fit_n, "fit_images": round((1 - HOLDOUT) * method.fit_n),
        "subset_seed": SUBSET_SEED, "lr_source": "fixed" if method.lr is not None else "seed-0 grid at this N"}
    seeds = {"seed": seed, "split": SPLIT_SEED, "loader": seed, "torch": seed} | ({} if method.fit_n is None
        else {"subset": SUBSET_SEED})
    target = {} if teacher.path is None else {"teacher": teacher.path}
    prov = PV.record("methods.grid_fit", seeds, method.streams, {**target, **PV.checkpoint(ad, seed)},
        {"teacher": ad.teacher_draws}, dict(method.settings) | {"lrs": sorted(grid_rec), "epoch_cap": method.cap(ad),
        **method.knobs(ad), "patience": ES_PATIENCE, "warmup_steps": WARMUP_STEPS, "grad_clip": GRAD_CLIP,
        "fit_n": ad.fit_n, "holdout": HOLDOUT, "max_extend": MAX_EXTEND})
    return budget | {"method": method.name, "grid": grid_rec, "lr": lr, "flags": flags, "state": states[lr],
        "extensions": extensions, "fit_n": ad.fit_n, "holdout": 0.2, "rank": method.rank, "head_lr_mult": HEAD_LR_MULT,
        "teacher": "labels" if teacher.path is None else teacher.path.name, "gpu": TOL.device_gpu(dev),
        "protocol": {"lr": "fixed" if method.lr is not None else "seed-0 grid",
        "epoch_cap": method.cap(ad), "rules": method.rules, "scales": method.scales_name(ad), **noise_tag(),
        **method.protocol(ad), **method.fit_settings()}, "provenance": prov}


def grid_record(rec: dict, lr: float, n_par: int) -> dict:
    """A method's fit_one record of one lr."""
    return rec | {"lr": lr, "n_trainable": n_par, "best_at_first_check": rec["best_epoch"] <= 1,
        "hit_epoch_cap": rec["hit_epoch_cap"]}


def grid_extra(fit: dict) -> dict:
    """The row fields score adds for a grid fit."""
    r = fit["grid"][fit["lr"]]
    return {"fit_lr": fit["lr"], "fit_holdout": r["best_holdout_nll"], "best_epoch": r["best_epoch"],
        "stopped_epoch": r["stopped_epoch"], "n_trainable": r["n_trainable"], "fit_flags": fit["flags"]}
