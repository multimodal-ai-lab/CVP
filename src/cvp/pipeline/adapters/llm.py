"""The Llama-2-7B LoRA models: OpenBookQA and ARC-Challenge under the IVON-LoRA and the BLoB posteriors.

The head is "choice": the softmax over the answer letters' logits (4 letters; ARC-C under BLoB 5). IVON-LoRA uses
seeds 21 / 42 / 87, BLoB seeds 1-3. The networks load only in the models' own venvs (IVON-LoRA: Python 3.10 /
torch 2.2; BLoB: Python 3.12 / torch 2.4). So cvp.pipeline.run runs every command of an LLM model there
(run.elsewhere, venv_command). At module level this file imports nothing of cvp.models or of those venvs. What needs
no network (port, map_logits, the stored students) reads the stored captures.
"""
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from cvp.data.text import TASKS, Prompts
from cvp.pipeline import cli, config, placement as P, provenance as PV
from cvp.pipeline.adapters.base import Inputs, ModelAdapter, Resources
from cvp.pipeline.config import BAYESIAN_PEFT, IVON_LORA, REPO

PRODUCERS = {"ivon_lora": IVON_LORA, "blob": BAYESIAN_PEFT}   # posterior -> its repo: the venv and the network's code
VENVS = {k: root / ".venv" / "bin" / "python" for k, root in PRODUCERS.items()}
DATASETS_CACHE = IVON_LORA / "hf_datasets_cache"   # both posteriors' offline HF datasets
RULES = {"cvp": ("q_var_lin", "quadrature", "mvp", False), "streamlining": ("v_only", "delta", "streamlined", True)}
#           rules -> (attention mode, SwiGLU rule, RMSNorm rule, cvp_config.lora_collapsed)
LAYER_SITES = (("t_ln1o", "norm_out"), ("t_abr", "branch"), ("t_attn", "residual"), ("t_ln2o", "norm_out"),
    ("t_act", "act_out"), ("t_mbr", "branch"), ("t_mlp", "residual"))   # LlamaCVP's per-layer scales, log_T order
STORED_TOL, HEAD_TOL = 0.05, 1e-3   # head_inputs: max |MAP logit - stored MAP logit| (the producers' passes) and
#                                     max |MAP logit - the cached head on the MAP head input| (the hook's position)
BOOT = ("import runpy, sys, types; m = types.ModuleType('cvp.models'); m.__path__ = [{models!r}]; "
    "sys.modules['cvp.models'] = m; runpy.run_module({module!r}, run_name='__main__', alter_sys=True)")


def own_venv(python: Path) -> bool:
    """This interpreter runs in the venv of `python`."""
    return Path(sys.prefix).resolve() == python.parents[1].resolve()


def venv_env(posterior: str) -> dict:
    """The environment of a process in the posterior's venv: CVP's src and the producer repo on PYTHONPATH (the
    network imports the producer's modules by name), the offline HF datasets cache, the tokenizers' thread pool off
    (the fit's forks after tokenizing printed a warning each)."""
    return os.environ | {"PYTHONPATH": os.pathsep.join((str(REPO / "src"), str(PRODUCERS[posterior]))),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_DATASETS_CACHE": str(DATASETS_CACHE),
        "TOKENIZERS_PARALLELISM": "false"}


def venv_command(ad: "LLMAdapter", argv: list, module: str = "cvp.pipeline.run") -> tuple[list, dict]:
    """(command, environment) of `<module> argv` (cvp.pipeline.run or cvp.pipeline.capture) in the model's venv:
    cvp.models is stubbed (its transformers-5 model zoo never imports), CVP's src and the producer repo are on
    PYTHONPATH, and the HF datasets cache is offline."""
    boot = BOOT.format(models=str(REPO / "src" / "cvp" / "models"), module=module)
    return [str(ad.venv), "-c", boot, *argv], venv_env(ad.posterior)


class LLMTwin(nn.Module):
    """The Network's twin f(input_ids, attention_mask, **temps) with the variance scales log_T over the adapter's
    sites(): T scales the standard deviation (VarianceScale's convention), so a site's variance is multiplied by
    exp(2 log_T); _mask holds the sites a placement trains, the others stay at T = 1. f is a plain function, so
    parameters() is log_T alone."""

    def __init__(self, f, names: list, picked: list):
        super().__init__()
        self.f, self.names = f, names
        self.log_T = nn.Parameter(torch.zeros(len(names)), requires_grad=any(picked))
        self.register_buffer("_mask", torch.tensor(picked, dtype=torch.float32))

    def forward(self, x):
        k = (2 * self.log_T * self._mask).exp()
        t = dict(zip((s for s, _ in LAYER_SITES), k[:-2].view(len(LAYER_SITES), -1)))
        return self.f(x["input_ids"], x["attention_mask"], grad_checkpoint=torch.is_grad_enabled(), t_fn=k[-2],
            t_logit=k[-1], **t)

    def positions(self) -> list:
        return self.names

    def n_temperatures(self) -> int:
        return int(self._mask.sum())


@dataclass(frozen=True)
class LLMModel:
    posterior: str               # ivon_lora / blob
    n_classes: int
    capture: str                 # the capture npz, {seed}
    out: str                     # the fit files' dir, {seed}
    heldout: tuple = ()          # ARC-C: the held-out MC capture(s), {seed}, concatenated along the draws
    # draws: the capture's test_mc and the train teacher (its train_* keys, or the held-out captures' mc) hold the
    # adapter's ref_draws / teacher_draws (adapters/base.py "MC", 256); port checks both


# results/<model>/: mc_capture/ the producers' MC captures, run/ the fit dirs
OI, AI, OB, AB = (f"results/{m}" for m in ("obqa_llama2_lora_ivon", "arcc_llama2_lora_ivon", "obqa_llama2_lora_blob",
    "arcc_llama2_lora_blob"))
MODELS = {
    "obqa_llama2_lora_ivon": LLMModel("ivon_lora", 4, f"{OI}/mc_capture/openbookqa_seed{{seed}}_step10000.npz",
        f"{OI}/run/seed{{seed}}_step10000"),
    "arcc_llama2_lora_ivon": LLMModel("ivon_lora", 4, f"{AI}/mc_capture/ARC-Challenge_seed{{seed}}_step10000.npz",
        f"{AI}/run/seed{{seed}}_step10000", (f"{AI}/run/seed{{seed}}_step10000/heldout_val_mc256.npz",)),
    "obqa_llama2_lora_blob": LLMModel("blob", 4, f"{OB}/mc_capture/obqa_seed{{seed}}_flipout.npz",
        f"{OB}/run/seed{{seed}}"),
    "arcc_llama2_lora_blob": LLMModel("blob", 5, f"{AB}/mc_capture/ARC-Challenge_seed{{seed}}_flipout.npz",
        f"{AB}/run/seed{{seed}}",
        tuple(f"{AB}/run/seed{{seed}}/heldout_arctest_mc{h}.npz" for h in ("0_128", "128_256"))),
}


def teacher_from_logits(mc: np.ndarray) -> dict:
    """The teacher keys of capture.teacher from stored MC logits [N, S, K] (float64): mean predictive, log-softmax
    moments (the L-EDD target), mean draw entropy and the official Proxy-EnD2 statistic mkl_official = E_s KL(pbar ||
    p_s) (heads.member_kl; the captures' train_mkl, student_models.ProxyOfficial's key)."""
    zt = torch.log_softmax(torch.as_tensor(mc, dtype=torch.float64), -1)
    p = zt.exp()
    pbar, ent = p.mean(1), -(p * zt).sum(-1).mean(1)
    zm = zt.mean(1)
    return {"probs": pbar.float().numpy(), "probs_f64": pbar.numpy(), "logit_mean": zm.float().numpy(),
        "logit_var": (zt.pow(2).mean(1) - zm * zm).clamp_min(0).float().numpy(),
        "mean_sample_entropy": ent.float().numpy(),
        "mkl_official": (pbar * (pbar.clamp_min(1e-300).log() - zm)).sum(-1).numpy()}


class LLMAdapter(ModelAdapter):
    """The adapter of one Llama-2-7B LoRA model; the network, posterior and twin load only in the model's venv.

        network     cvp.models.llm_lora.IvonNetwork / BlobNetwork: the fp32 PEFT network on `device`, one seed at a time, with
                    its answer-token readout and the task's prompts (cvp.data.text: TASKS, Prompts)
        build_twin  LLMTwin: the scales log_T over sites() (7 per decoder layer, then the final norm and the logit:
                    226 on Llama-2-7B); a Placement's scalar scale act compiles to a mask
        loader      batches of (Inputs(input_ids, attention_mask), labels, rows), left padded by the network's collate
        map_logits  the stored MAP logits of the pool and the test set, so the MAP methods run on CPU
        head_inputs the capture step (never a default) of the learned-point hybrids' cache (methods/hybrid_cache.py)
        fit_split   default_rng(0).permutation(n): the first round(0.2 n) rows are the holdout
        fit         the stored fits' protocol: 4 prompts per optimizer step, a holdout
                    check at every epoch end, a cap of 3000 optimizer steps, 256 readout draws, a constant lr; the
                    method cvp_layer adds the cap rule (a late best check refits at 6000 steps)
    """
    head = "choice"
    capture_steps = ("port", "head_inputs")
    head_cache = True            # the hybrids run on head_cache_path's arrays (methods/hybrid_cache.py)
    fit_n = "all"
    head_attr = "lm_head"
    lora_patterns = ()
    mc_batch = 16                # the captures' MC batch
    stored_methods = ("bdk", "ledd", "pend2")
    ported_flops = True
    fit_batch, accum = 4, 1      # 4 prompts per optimizer step
    check_every = None           # a holdout check at every epoch end
    step_caps = MappingProxyType({"cvp": 3000, "cvp_layer": 3000})
    fit_draws = 256              # the readout draws of the fit loss
    fit_plateau = False          # Adam at a constant lr
    score_batch = 8              # prompts per no-grad twin pass
    num_workers = 0
    n_layers = 32                # Llama-2-7B's decoder layers: sites()
    device = torch.device("cuda")   # where the network loads (the int8 base needs CUDA); the CPU check sets "cpu"

    def __init__(self, model: str):
        self.model, self.cfg = model, MODELS[model]
        self.posterior, self.n_classes = self.cfg.posterior, self.cfg.n_classes
        self.venv = VENVS[self.posterior]
        self.resources_ = Resources(1, 80, {"capture": 4 * 3600, "fit": 3 * 3600, "map_t": 60, "map_vs": 60,
            "score": 2 * 3600})
        self.rules, self._net = None, None

    def checkpoint(self, seed: int) -> Path:
        return REPO / self.cfg.capture.format(seed=seed)

    # ── the network, in the model's venv ─────────────────────────────────────

    def build_network(self, seed: int):
        """The Network (cvp.models.llm_lora) of this model and seed on self.device."""
        if not own_venv(self.venv):
            raise RuntimeError(f"{self.model}: the network loads only in {self.venv} (cvp.pipeline.run goes there)")
        from cvp.models.llm_lora import NETWORKS
        return NETWORKS[self.posterior](TASKS[self.model][0], seed, self.device)

    def network(self, seed: int):
        """The loaded Network of `seed` (one at a time: the fp32 Llama-2-7B holds about 27 GB)."""
        if self._net is None or self._net[0] != seed:
            self._net = None
            self._net = (seed, self.build_network(seed))
        return self._net[1]

    def _device(self, dev: torch.device) -> None:
        if torch.device(dev).type != self.device.type:
            raise RuntimeError(f"{self.model}: asked for {dev}, the network loads on {self.device}")

    def load(self, seed: int, dev: torch.device):
        """(the MAP answer readout: Inputs -> logits [B, K], the Network: its posterior)."""
        self._device(dev)
        net = self.network(seed)
        return net.map_logits, net

    def sampler(self, post, dev: torch.device, rng: str | None = None):
        """The MC draws of the producer's captures: IVON-LoRA a FlatSampler of N(mean, var) on its trainable LoRA
        weights; BLoB its own flipout forward (llm_lora.FlipoutSampler: per-token signs, so a narrower predictive than
        one weight draw per input; torch's generators, whatever rng says)."""
        from cvp.sampling import FlatSampler
        self._device(dev)
        if self.posterior == "blob":
            return post.sampler()
        return FlatSampler.from_named_variances(post.model, post.var, dev, rng or config.sampler_rng())

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        """Set the RULES entry: cvp = noisy-query attention (q_var_lin), quadrature SwiGLU, CVP RMSNorm, the exact
        LoRA map and the sampled softmax; streamlining = v_only attention, delta SwiGLU, linearised RMSNorm, the
        merged-weight LoRA rule (lora_collapsed) and the probit readout."""
        from cvp.models.cvp.config import FinalSoftmaxApproximation as F, config as cvp_config
        collapsed = RULES[rules][3]
        cvp_config.lora_collapsed, cvp_config.lora_rank_covariance = collapsed, not collapsed
        cvp_config.final_softmax_method = F.PROBIT if collapsed else F.SAMPLING
        cvp_config.final_softmax_samples = n_draws
        self.rules = rules

    def sites(self, seed: int) -> list:
        return [P.Site(f"{s}.{i}", kind) for s, kind in LAYER_SITES for i in range(self.n_layers)] + [
            P.Site("t_fn", "norm_out"), P.Site("t_logit", "logit")]

    def build_twin(self, seed: int, dev: torch.device, scales, hidden: bool = False):
        """LLMTwin under the configured rules; scales None (every T = 1) or a Placement (its scalar scale act);
        hidden: it returns (the head input pair at t_fn, the logit pair)."""
        self._device(dev)
        sites = self.sites(seed)
        if scales is None:
            picked = [False] * len(sites)
        elif isinstance(scales, P.Placement) and (scales.shape, scales.act) == ("scalar", "scale"):
            picked = [P.picks(scales, s) for s in sites]
        else:
            raise NotImplementedError(f"{self.model}: scales {scales!r} (a Placement with scalar scales only)")
        f = self.network(seed).twin(*RULES[self.rules][:3], hidden=hidden)
        return LLMTwin(f, [s.name for s in sites], picked).to(dev)

    def _prompts(self, seed: int, split: str, labels: np.ndarray) -> Prompts:
        """The split's prompts, their labels checked against the capture's (the rows every file is keyed by)."""
        ds = Prompts(self.network(seed).prompts, split)
        if not np.array_equal([ds.prompts.label(ds.ds[i]) for i in range(len(ds))], labels):
            raise RuntimeError(f"{self.model} seed {seed}: the {split} split's labels differ from the capture's")
        return ds

    def train_images(self, seed: int) -> Prompts:
        return self._prompts(seed, TASKS[self.model][2], self._pool_capture(seed)["labels"])

    def test_images(self, seed: int) -> Prompts:
        with np.load(self.checkpoint(seed)) as z:
            labels = z["test_labels"]
        return self._prompts(seed, TASKS[self.model][1], labels)

    def loader(self, ds: Dataset, batch: int, shuffle: bool = False, seed: int = 0) -> DataLoader:
        """Batches of (Inputs(input_ids, attention_mask), labels, rows) of (example, label, row) items, left padded by
        the loaded network's prompts."""
        prompts = self._net[1].prompts

        def collate(items):
            b = prompts.collate([x for x, _, _ in items])
            return (Inputs(input_ids=b["input_ids"], attention_mask=b["attention_mask"]), b["labels"],
                torch.as_tensor([r for _, _, r in items]))
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
            num_workers=self.num_workers, collate_fn=collate)

    # ── stored data ──────────────────────────────────────────────────────────

    def _pool_capture(self, seed: int) -> dict:
        """{map [N, K] logits, labels, mc [N, S, K] logits or None (OBQA: the teacher keys are in the capture)}."""
        if not self.cfg.heldout:
            with np.load(self.checkpoint(seed)) as z:
                return {"map": z["train_map"], "labels": z["train_labels"], "mc": None}
        parts = [np.load(REPO / f.format(seed=seed)) for f in self.cfg.heldout]
        for z in parts[1:]:
            if not (np.array_equal(z["labels"], parts[0]["labels"]) and np.array_equal(z["map"], parts[0]["map"])):
                raise RuntimeError(f"{self.model} seed {seed}: the held-out halves differ in labels or MAP")
        return {"map": parts[0]["map"], "labels": parts[0]["labels"],
            "mc": np.concatenate([z["mc"] for z in parts], 1)}

    def map_logits(self, seed: int, split: str) -> torch.Tensor:
        """The stored MAP logits: split "pool" (the fit pool, rows in teacher order) or "test"."""
        if split == "pool":
            return torch.as_tensor(self._pool_capture(seed)["map"], dtype=torch.float32)
        with np.load(self.checkpoint(seed)) as z:
            return torch.as_tensor(z["test_map"], dtype=torch.float32)

    def predictives_path(self, seed: int) -> Path:
        """The stored predictives beside the report."""
        return self.dir() / f"predictives_seed{seed}.npz"

    def stored_key(self, seed: int, method: str) -> str | None:
        """The npz prefix of the paper method's report key (cvp.evaluation.names.record: the file may carry the old
        name) if predictives_seed<N>.npz holds its probs, else None."""
        from cvp.evaluation import names, reports
        if method not in self.stored_methods or not self.predictives_path(seed).exists():
            return None
        key = reports.load(self.model, seed)["paper_methods"].get(method)
        with np.load(self.predictives_path(seed)) as z:
            stored = {names.record(f[:-len("/probs")]): f[:-len("/probs")] for f in z.files if f.endswith("/probs")}
        return stored.get(key)

    def stored_source(self, seed: int, method: str) -> str | None:
        key = self.stored_key(seed, method)
        return None if key is None else f"{self.predictives_path(seed).name}:{key}"

    def stored_predictive(self, seed: int, method: str) -> dict:
        """The paper method's test predictive from the stored predictives_seed<N>.npz beside the report: <report method
        key>/probs, /mi, /logit_mean + /logit_var or /alpha, and the test labels. The method's key is the ported report's paper_methods entry."""
        key = self.stored_key(seed, method)
        with np.load(self.predictives_path(seed)) as z:
            out = {f: z[f"{key}/{f}"] for f in ("probs", "mi", "logit_mean", "logit_var", "alpha")
                if f"{key}/{f}" in z.files}
            labels = z["labels"]
        return out | {"ids": None, "labels": labels, "source": self.stored_source(seed, method)}

    def fit_split(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self._pool_capture(seed)["labels"])
        perm = np.random.default_rng(0).permutation(n)
        n_hold = round(n * 0.2)
        return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])

    def test_ids(self, seed: int) -> np.ndarray:
        """The test split's row in HF order after the filters (no example ids are stored)."""
        with np.load(self.checkpoint(seed)) as z:
            return np.arange(len(z["test_labels"]), dtype=np.int64)

    # ── the learned-point hybrids' cache ─────────────────────────────────────

    def head_cache_path(self, seed: int) -> Path:
        return self.dir() / f"head_inputs_seed{seed}.npz"

    @torch.no_grad()
    def head_inputs(self, seed: int, dev: torch.device) -> None:
        """Write head_cache_path: for the pool (teacher order) and the test rows at t_fn (the head input) and t_logit,
        <split>_<prefix>_<site>_mean / _var of CVP at the paper fit's scales (prefix cvp) and of Streamlining at T = 1
        (sl), the MAP activation <split>_map_<site>_mean (its logits checked against the stored MAP logits), and
        map_unit_var_<site>: the mean over the fit rows of the activation's variance over hybrid.INIT_DRAWS weight draws
        (hybrid.frozen_cache's draws: key HYBRID_POOL_STREAM per pool batch of mc_batch, fit rows first); the head's
        answer rows (network.head_spec), the site indices and names."""
        from cvp.pipeline.config import HYBRID_POOL_STREAM
        from cvp.pipeline.methods import base as B, hybrid as H
        from cvp.pipeline.methods.hybrid_cache import CacheHead
        from cvp.pipeline.methods.twin import TwinMethod
        dest = self.head_cache_path(seed)
        if dest.exists():
            print(f"head_inputs: {dest.name} exists, skipping", flush=True)
            return
        self._device(dev)
        t0, net, out = time.time(), self.network(seed), {}
        cvp = TwinMethod("cvp", "cvp", "cvp_placement")
        paper = B.load_fit(self, seed, cvp.fit_name(self, seed))
        if paper is None:
            raise FileNotFoundError(f"{self.model} seed {seed}: no paper CVP fit (run --adopt)")
        sets = {"pool": self.pool(seed), "test": self.test_set(seed)}
        sampler = self.sampler(net, dev)
        fit_ids, hold_ids = self.fit_split(seed)
        order = [*fit_ids.tolist(), *hold_ids.tolist()]
        stored, worst = {s: self.map_logits(seed, s) for s in ("pool", "test")}, 0.0
        spec = net.head_spec()
        head = CacheHead(spec).to(dev)
        for split, rows in (("pool", order), ("test", list(range(len(sets["test"]))))):
            h_all, z_all, var, n_init = {}, {}, 0, 0
            for b, (x, _, r) in enumerate(self.loader(Subset(sets[split], rows), self.mc_batch)):
                x = x.to(dev)
                h, z = net.map_hidden(x)
                d, dh = (z.cpu() - stored[split][r]).abs().max().item(), (head(h) - z).abs().max().item()
                worst = max(worst, d)
                if d > STORED_TOL or dh > HEAD_TOL:
                    raise RuntimeError(f"{self.model} seed {seed} {split} batch {b}: MAP logits differ from the "
                        f"stored ones by {d:.3g} (tolerance {STORED_TOL}), from the head on the head input by {dh:.3g} "
                        f"(tolerance {HEAD_TOL})")
                h_all |= dict(zip(r.tolist(), h.cpu()))
                z_all |= dict(zip(r.tolist(), z.float().cpu()))
                nf = min(len(r), len(fit_ids) - n_init) if split == "pool" else 0
                if nf > 0:   # hybrid.frozen_cache's draws on the batch's fit rows
                    sampler.seed(H.key(HYBRID_POOL_STREAM, b))
                    draws = []
                    for _ in range(H.INIT_DRAWS):
                        with sampler.draw():
                            draws.append([t[:nf].double() for t in net.map_hidden(x[:nf])])
                    var = var + torch.cat([torch.stack(t).var(0).sum(0) for t in zip(*draws)]).cpu()
                    n_init += nf
                if b % 10 == 0:
                    print(f"  head_inputs map {split}: batch {b + 1} / {math.ceil(len(rows) / self.mc_batch)} "
                        f"(max |logit - stored| {d:.2e}, |logit - head| {dh:.2e}) [{(time.time() - t0) / 60:.1f} min]", flush=True)
            out[f"{split}_map_fn_mean"] = torch.stack([h_all[i] for i in range(len(rows))]).numpy()
            out[f"{split}_map_logit_mean"] = torch.stack([z_all[i] for i in range(len(rows))]).numpy()
            if split == "pool":
                d = out["pool_map_fn_mean"].shape[1]
                out["map_unit_var_fn"], out["map_unit_var_logit"] = (var[:d] / n_init).float().numpy(), (
                    var[d:] / n_init).float().numpy()
        for prefix, rules, scales in (("cvp", "cvp", cvp.scales(self)), ("sl", "streamlining", None)):
            self.configure(rules, self.fit_draws)
            twin = self.build_twin(seed, dev, scales, hidden=True).eval()
            if prefix == "cvp":
                self.load_temperatures(twin, paper["state"])
            for split, ds in sets.items():
                got = []
                for k, (x, _, _) in enumerate(self.loader(ds, self.score_batch)):
                    got.append([t.float().cpu() for pair in twin(x.to(dev)) for t in (pair.mean, pair.var)])
                    if k % 20 == 0:
                        print(f"  head_inputs {prefix} {split}: batch {k + 1} / {math.ceil(len(ds) / self.score_batch)}"
                            f" [{(time.time() - t0) / 60:.1f} min]", flush=True)
                for j, key in enumerate(("fn_mean", "fn_var", "logit_mean", "logit_var")):
                    out[f"{split}_{prefix}_{key}"] = torch.cat([g[j] for g in got]).numpy()
        names = [s.name for s in self.sites(seed)]
        cli.save_npz(dest, **out, **spec, sites=np.array([names.index("t_fn"), names.index("t_logit")]),
            site_names=np.array(["t_fn", "t_logit"]), init_draws=H.INIT_DRAWS, map_stored_maxdiff=worst,
            provenance=json.dumps(PV.record("llm.head_inputs", {"seed": seed}, None, {"paper_fit": B.fit_path(self,
            seed, cvp.fit_name(self, seed)), "checkpoint": self.checkpoint(seed)})))
        print(f"head_inputs: {dest} ({dest.stat().st_size / 2 ** 20:.0f} MiB) [{(time.time() - t0) / 60:.1f} min]",
            flush=True)

    # ── port and adopt ───────────────────────────────────────────────────────

    def port(self, seed: int, dev: torch.device) -> None:
        """Write the pipeline's teacher, test reference, stored draws (float16 softmax of every test draw) and curve
        json from the stored capture npz (CPU). On ARC-C the fits and their teacher use the held-out split's MC-256
        capture: IVON the HF validation 295, BLoB the HF test 1,172 in two MC-128 halves."""
        from cvp.evaluation import reports
        dest = self.own_teacher_path(seed)
        if not dest.exists():
            pc = self._pool_capture(seed)
            if pc["mc"] is None:
                with np.load(self.checkpoint(seed)) as z:   # train_mkl: Proxy-EnD2's official statistic
                    t = {k: z[f"train_{k}"] for k in ("probs", "probs_f64", "logit_mean", "logit_var",
                        "mean_sample_entropy")} | {"mkl_official": z["train_mkl"]}
            else:
                if pc["mc"].shape[1] != self.teacher_draws:
                    raise RuntimeError(f"{self.model} seed {seed}: a held-out teacher of {pc['mc'].shape[1]} draws, "
                        f"teacher_draws {self.teacher_draws}")
                t = teacher_from_logits(pc["mc"])
            files = [REPO / f.format(seed=seed) for f in self.cfg.heldout or (self.cfg.capture,)]
            cli.save_npz(dest, question_id=np.arange(len(pc["labels"]), dtype=np.int64), labels=pc["labels"],
                map_logits=pc["map"], **t, logit_normalisation="log_softmax", s_samples=self.teacher_draws,
                source=",".join(self.cfg.heldout or (self.cfg.capture,)).format(seed=seed),
                provenance=json.dumps(PV.record("port.teacher", {"seed": seed}, None,
                {f"source{i}": f for i, f in enumerate(files)}, {"teacher": self.teacher_draws})))
            print(f"port: {dest.name} ({len(pc['labels'])} pool rows)", flush=True)
        if self.testref_path(seed).exists():
            print(f"port: {self.testref_path(seed).name} exists, skipping", flush=True)
            return
        with np.load(self.checkpoint(seed)) as z:
            P = torch.softmax(torch.as_tensor(z["test_mc"], dtype=torch.float64), -1)
            p_map = torch.softmax(torch.as_tensor(z["test_map"], dtype=torch.float64), -1)
            labels = z["test_labels"].astype(np.int64)
        if P.shape[1] != self.ref_draws:
            raise RuntimeError(f"{self.model} seed {seed}: a test capture of {P.shape[1]} draws, ref_draws "
                f"{self.ref_draws}")
        pm, ent = P.mean(1), -(P * P.clamp_min(1e-300).log()).sum(-1).mean(1)
        ids = self.test_ids(seed)
        src = self.cfg.capture.format(seed=seed)
        prov = json.dumps(PV.record("port.test", {"seed": seed}, None, {"source": REPO / src},
            {"reference": P.shape[1]}))
        cli.save_npz(self.draws_path(seed), question_id=ids, labels=labels, draws=P.half().numpy(),
            mean_probs=pm.float().numpy(), mean_sample_entropy=ent.float().numpy(), s_samples=P.shape[1], source=src,
            provenance=prov)
        cli.save_npz(self.testref_path(seed), question_id=ids, labels=labels, mean_probs=pm.float().numpy(),
            mean_sample_entropy=ent.float().numpy(), map_probs=p_map.float().numpy(), s_samples=P.shape[1], source=src,
            provenance=prov)
        rep = reports.load(self.model, seed)
        self.curve_path(seed).write_text(json.dumps({"schema": reports.SCHEMA, "curve": rep["mc_curve"],
            "mc_reference": rep["mc_reference"], "source": str(reports.report_path(self.model, seed).relative_to(REPO)),
            "provenance": PV.record("port.curve", {"seed": seed}, inputs={"source": reports.report_path(self.model,
            seed)})}, indent=1))
        print(f"port: {self.testref_path(seed).name}, {self.draws_path(seed).name}, {self.curve_path(seed).name}",
            flush=True)

    def adopt_fit(self, seed: int, method: str):
        """cvp: the paper row's temps[_heldout]_q_var_lin_every_layer_lr0.01_cap<3000|6000>_exact.json (226 log T in
        the twin's order); streamlining: the row's T_logit (no fit file exists). Both become log_T on the standard
        deviation (LLMTwin): half the stored log scale on the variance."""
        from cvp.evaluation import reports
        if method not in ("cvp", "streamlining"):
            return None
        rep = reports.load(self.model, seed)
        key = rep["paper_methods"].get(method)
        if key is None:
            return None, "the ported report has no paper row"
        row = rep["methods"][key]
        if method == "streamlining":
            log_t = torch.tensor([math.log(row["T_logit"]) / 2])   # T_logit multiplies the variance
            return {"method": method, "lr": None, "flags": [], "state": {"log_T": log_t},
                "grid": {}, "protocol": {"lr": "grid", "rules": method, "scales": "logit"},
                "adopted_from": f"report row {key} (T_logit)"}, f"report row {key}"
        cap = next((c for c in ("cap3000", "cap6000") if c in key), None)
        if cap is None or not key.endswith("_exact"):
            return None, f"row {key}: not an exact every-layer fit with a cap"
        src = REPO / self.cfg.out.format(seed=seed) / (f"temps{'_heldout' if self.cfg.heldout else ''}"
            f"_q_var_lin_every_layer_lr0.01_{cap}_exact.json")
        if not src.exists():
            return None, f"no fit file {src.name}"
        t = json.loads(src.read_text())
        return {"method": method, "lr": t["lr"], "flags": ["hit epoch cap"] if t.get("hit_cap") else [],
            "state": {"log_T": torch.tensor(t["log_t"]) / 2}, "grid": {t["lr"]: {k: t[k] for k in ("holdout_kl",
            "best_check", "n_checks", "hit_cap", "steps", "best_epoch") if k in t}},
            "protocol": {"lr": "fixed", "steps_cap": int(cap[3:]), "rules": "cvp", "scales": "every_layer (226)"},
            "adopted_from": str(src.relative_to(REPO))}, src.name


def build(model: str, arg) -> LLMAdapter:
    return LLMAdapter(model)
