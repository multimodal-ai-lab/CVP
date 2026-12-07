"""Single-pass predictive uncertainty on a shipped posterior, next to MC weight sampling. Runs on CPU or GPU.

For N_IMAGES CIFAR-10 test images: the MAP network (the posterior mean), the MC predictive (S_MC weight draws) and
CVP's predictive from ONE forward pass that propagates mean and variance (every variance scale at 1, nothing fitted).
Everything comes through the model's pipeline adapter (cvp.pipeline.adapters). Prints accuracy, NLL and the KL
divergence from the MC predictive.

    uv run quickstart.py                                    # the CIFAR-10 ViT (after the README's install)
    uv run quickstart.py --model cifar10_resnet20_ivon      # the CIFAR-10 ResNet-20; needs ../ivon-experiments
"""
import argparse
import time

import torch
from torch.utils.data import Subset

from cvp.models.cvp.readout import final_softmax
from cvp.pipeline import adapters
from cvp.pipeline.capture import seed_draws

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

MODEL      = "cifar10_vitsubtiny_ivon"   # or "cifar10_resnet20_ivon" (both shipped in checkpoints/, seed 0)
N_IMAGES   = 1000             # test images; 10000 = the whole test set
S_MC       = 32               # MC weight draws of the reference; 8 (quick) / 32 / 256
N_DRAWS    = 1000             # draws of CVP's sampled softmax over the Gaussian logits (no network passes)
BATCH      = 250
SEED       = 0                # the shipped checkpoints are seed 0

# ══════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL, choices=["cifar10_vitsubtiny_ivon", "cifar10_resnet20_ivon"])
    parser.add_argument("--n", type=int, default=N_IMAGES, help="test images")
    parser.add_argument("--s", type=int, default=S_MC, help="MC weight draws")
    args = parser.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ad = adapters.get(args.model)
    ad.num_workers = 0
    net, post = ad.load(SEED, dev)                  # the MAP network and its posterior
    sampler = ad.sampler(post, dev)                 # MC weight draws of that posterior
    twin = ad.make_twin(SEED, dev, "cvp", None, n_draws=N_DRAWS).eval()   # CVP's moment maps, every scale at 1
    loader = ad.loader(Subset(ad.test_images(SEED), range(args.n)), BATCH)
    torch.manual_seed(SEED)
    out = {"MAP": [], f"MC-{args.s}": [], "CVP, 1 pass": []}
    labels, seconds, seen, t0 = [], {k: 0.0 for k in out}, 0, time.time()
    for i, (x, y) in enumerate(loader):
        x = x.to(dev)
        t = time.time()
        out["MAP"].append(torch.softmax(net(x), -1).cpu())
        seconds["MAP"] += time.time() - t
        t = time.time()
        seed_draws(sampler, i)
        p = 0.0
        for _ in range(args.s):
            with sampler.draw():                    # one posterior sample written into the weights, then restored
                p = p + torch.softmax(net(x), -1)
        out[f"MC-{args.s}"].append((p / args.s).cpu())
        seconds[f"MC-{args.s}"] += time.time() - t
        t = time.time()
        logits = twin(x)                            # ParamPair: mean and variance of every logit
        out["CVP, 1 pass"].append(final_softmax(logits).cpu())
        seconds["CVP, 1 pass"] += time.time() - t
        labels.append(y)
        seen += len(y)
        print(f"  {seen}/{args.n} images [{time.time() - t0:.0f} s]", flush=True)
    y = torch.cat(labels)
    probs = {k: torch.cat(v) for k, v in out.items()}
    mc = probs[f"MC-{args.s}"]
    print(f"\n{args.model}, {seen} test images, {dev.type}")
    print(f"  {'method':12s} {'accuracy':>8s} {'NLL':>7s} {'KL(MC || method)':>17s} {'seconds':>8s}")
    for k, q in probs.items():
        acc = 100 * (q.argmax(-1) == y).float().mean().item()
        nll = -q.gather(-1, y[:, None]).clamp_min(1e-12).log().mean().item()
        kl = (mc * (mc.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1).mean().item()
        print(f"  {k:12s} {acc:8.2f} {nll:7.4f} {kl:17.5f} {seconds[k]:8.1f}")


if __name__ == "__main__":
    main()
