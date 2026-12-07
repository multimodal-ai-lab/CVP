"""The model-adapter protocol: one ModelAdapter per model id holds everything the pipeline needs about a model.

Capture, the methods and the driver reach the MAP network, the posterior, the data, the CVP twin, the head and every
file only through the adapter, so no method module patches another module. The registry cvp.pipeline.adapters builds
one adapter per row of the model table. This module also holds Inputs (dict-valued batches), NamedVariances, Indexed,
MCCapture and pick (the stored MC captures of a spec model), Resources and halve_test (the test set's halves A and B).

    from cvp.pipeline import adapters
    ad = adapters.get("cifar10_resnet20_ivon"); net, post = ad.load(0, torch.device("cuda"))
"""
import copy
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from cvp.evaluation import names, reports
from cvp.model_table import S_MC
from cvp.pipeline import config
from cvp.pipeline.config import REPO
from cvp.sampling import ddp

M_VALUES = (1, 2, 4, 8, 16, 32, 64, 128, 256)   # the independent MC-m curve
HOLDOUT = 0.2                            # 80/20 fit / early-stopping holdout of the fit pool
SPLIT_SEED = 0                           # the draw and split of the fit pool
HALF_SEED = 0                            # the permutation of the test rows into halves A and B (halve_test)


def halve_test(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(half A, half B) of the test rows 0..n-1: the first n // 2 and the rest of one seeded permutation (HALF_SEED),
    each sorted; disjoint, together every row."""
    perm = np.random.default_rng(HALF_SEED).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


class Inputs(dict):
    """A batch of dict-valued model inputs (default_collate keeps the class): .to(dev) moves every tensor, len() is the
    batch size and a slice selects rows, so a method module treats it like an image tensor."""

    def to(self, dev, non_blocking: bool = False) -> "Inputs":
        return Inputs({k: v.to(dev, non_blocking=non_blocking) if torch.is_tensor(v) else v for k, v in self.items()})

    def __len__(self) -> int:
        return len(next(v for v in self.values() if torch.is_tensor(v)))

    def __getitem__(self, k):
        """A key's value, or for a slice the batch rows it selects (tensors and lists)."""
        if isinstance(k, slice):
            return Inputs({n: v[k] if torch.is_tensor(v) or isinstance(v, list) else v for n, v in self.items()})
        return super().__getitem__(k)


class NamedVariances:
    """posterior "var_params": the per-parameter variances of `model` (FlatSampler.from_named_variances)."""

    def __init__(self, model: torch.nn.Module, variances: dict):
        self.model, self.variances = model, variances


class Indexed(Dataset):
    """(x, y, row) of a dataset that yields (x, y): the row is the id every file of the pipeline is keyed by."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        x, y = self.ds[i]
        return x, y, i

    def __getitems__(self, idx: list) -> list:
        """A whole batch through the wrapped dataset's own __getitems__ where it has one (spec.SpecItems:
        ViLT pads a batch's images to one size)."""
        if not hasattr(self.ds, "__getitems__"):
            return [self[i] for i in idx]
        return [(x, y, i) for (x, y), i in zip(self.ds.__getitems__(idx), idx)]


@dataclass(frozen=True)
class MCCapture:
    """One stored MC capture of one seed and split, as its producer wrote it: the file, or its row shards in order
    (REPO-relative), the draws it holds, and whether it stores the exact prefix means beside the full budget
    (`probs_m<k>` / `mi_m<k>`: distill_teacher_<model>.py's captures) or the full budget only (the MC-256 completion's
    combined files). The one-place MC configuration: an adapter lists its captures per seed and its
    draws (teacher_draws / ref_draws); every consumer reads pick(captures, draws) and its key()."""
    files: tuple
    draws: int
    prefixes: bool = True

    def paths(self) -> list[Path]:
        return [REPO / f for f in self.files]

    def key(self, mc: int, stem: str = "probs") -> str:
        """The array of the mc-draw estimate: `stem` (the full budget) or the stored prefix `<stem>_m<mc>`."""
        if mc == self.draws:
            return stem
        if mc < self.draws and self.prefixes:
            return f"{stem}_m{mc}"
        raise ValueError(f"{self.files[0]}: no {mc}-draw {stem} in an MC-{self.draws} capture"
            + ("" if self.prefixes else " without prefixes"))


def pick(captures, mc: int) -> MCCapture:
    """The capture a consumer at mc draws reads: the one that holds exactly mc draws, else the smallest larger one
    that stores its mc-draw prefix."""
    exact = [c for c in captures if c.draws == mc]
    if len(exact) > 1:
        raise ValueError(f"two MC-{mc} captures: {[c.files for c in exact]}")
    larger = sorted((c for c in captures if c.draws > mc and c.prefixes), key=lambda c: c.draws)
    if not exact and not larger:
        raise ValueError(f"no capture with {mc} draws among {[(c.files[0], c.draws) for c in captures]}")
    return exact[0] if exact else larger[0]


@dataclass(frozen=True)
class Resources:
    """What one unit of a method needs (the launcher sizes jobs by it). Seconds are first estimates per unit: capture
    and score per seed, fit per (method, seed), map_t / map_vs per seed; measured rates replace them."""
    gpus: int
    mem_gb: int
    seconds: dict


class ModelAdapter:
    """One model's route to its network, posterior, data, twin, head and files; one subclass per family.

    A subclass implements load, checkpoint, train_images and test_images (or pool and test_set), configure, build_twin
    and sites, and sets the class attributes. make_twin is concrete: it calls configure, then build_twin.
    adapters.get sets seeds, cvp_placement, teacher_draws, ref_draws and teacher from the model table row.

        model       load(seed, dev) -> (MAP net: x -> logits [B, K], posterior); `posterior` names the kind: "ivon" /
                    "ivon2" (an IVON optimizer), "var_params" (NamedVariances), "kron" (KFAC Laplace), "ivon_lora" /
                    "blob" (the LLMs, drawn in their own venv); sampler(post, dev) returns the FlatSampler
        data        pool(seed) / test_set(seed): (x, y, row) through the eval transform, where row keys every file and
                    record; test_ids(seed): the dataset's own ids; fit_split(seed): the (fit, holdout) rows of the pool;
                    val_split (from the model table): a held-out labelled validation split, val_images(seed), which
                    on_val() makes the pool of the fits with fit data "val"; rank_loader(ds, batch): this
                    process's contiguous batches under --gpus N
        twin        configure(rules) sets the global cvp_config (a singleton); make_twin(seed, dev, rules, scales)
                    returns x -> ParamPair(mean, var) of the logits; rules is a name of map_sets or a MapSet
                    (cvp.models.cvp.config: per-layer rules attached to the twin); scales is None (every scale at 1),
                    a Placement over sites(seed) (the scale sites in log_T order) or a mode string; scale_acts
                    and modality_tie: the placement acts and the placement tie that build_twin supports
        head        "softmax", "sigmoid" (VQAv2) or "choice" (the LLMs); readout_kind() "sampled" / "probit";
                    probit(pair) the closed-form readout; draw_chunk: the chunk size of the sampled readout
        inputs      a model input can be a dict (the VLMs): an Inputs batch has .to(dev) and len() like a tensor
        students    head_attr (the classifier the L-EDD head wraps), lora_patterns, student_net(seed, dev)
        fit         the settings of the twin and student fits: fit_batch x accum (the examples per optimizer step),
                    check_every (fit examples between two holdout checks; None: at every epoch end), epoch_caps and
                    step_caps (per method stem; a step cap replaces the epoch cap), fit_draws (the readout draws of a
                    twin fit), fit_plateau (the twin fits' plateau lr schedule)
        knobs       mc_batch (it fixes the draws: the noise is seeded per batch), score_batch, num_workers, fit_n,
                    m_values, cvp_placement, capture_steps, bench_flops
        MC          teacher_draws / ref_draws: the draws of the train teacher and the test reference; the capture
                    loops, the file names and every consumer read them; a spec adapter lists its stored captures
                    (MCCapture, pick)
        budget      budget_methods: the paper methods of the budget group; own_split_budget: _n<N> methods on its own
                    fit_split
        stored      stored_methods: paper methods read from saved files (stored_source, stored_predictive, stored_fit)
        port        port(seed, dev): a spec model's stored captures rewritten in the pipeline's files
        adopt_fit   adopt_fit(seed, method) -> (fit, why) for a stored fit, or None for the generic rule
        map_logits  map_logits(seed, split): stored MAP logits or None (the LLMs: the MAP methods then run on CPU)
        venv        None (this interpreter) or the python of the model's own venv (the LLMs, adapters/llm.py)
        paths       every file under REPORT_DIRS[model]: teacher_path, the test reference, curve, draws, fit files
        view        None, or the views.View of a view's adapter copy
        resources   resources(): GPUs, memory and estimated seconds per unit for the dispatcher
    """
    model: str
    head: str = "softmax"
    seeds: tuple = (0, 1, 2, 3, 4)
    n_classes: int
    methods: tuple = reports.PAPER_METHODS
    head_attr: str
    lora_patterns: tuple
    mc_batch: int
    teacher_draws: int = S_MC            # MC draws of the train teacher (capture's teacher step, its file name)
    ref_draws: int = S_MC                # MC draws of the test reference and its stored draws (file names)
    teacher: str | None = None           # the model table's choice of train teacher file (teacher_path)
    score_batch: int = 256               # the twins' test batch (D.predictive's draws follow it)
    fit_batch: int = 64
    accum: int = 4
    step_caps: dict = MappingProxyType({})   # method stem -> its fit's optimizer-step cap, in place of the epoch cap
    fit_plateau: bool = True             # the twin fits' plateau lr schedule (ReduceLROnPlateau on the holdout checks)
    num_workers: int = 4
    fit_n: int | str = 10000
    m_values: tuple = M_VALUES
    cvp_placement: str = "all_sites"
    map_sets: tuple = ("cvp", "streamlining")
    scale_acts: tuple = ("scale",)
    modality_tie: bool = False           # True: build_twin takes a placement with tie (the VLMs' lang / vis sites)
    budget_methods: tuple = ()
    own_split_budget: bool = False
    epoch_caps: dict = MappingProxyType({})
    capture_steps: tuple = ("teacher", "test")
    bench_flops: str | None = None
    resources_: Resources
    posterior: str = "ivon"
    venv: Path | None = None
    head_cache: bool = False             # True: the hybrids run on cached head inputs (methods/hybrid_cache.py, LLMs)
    draw_chunk: int = 100
    stored_methods: tuple = ()
    ported_flops: bool = False           # True: score builds the FLOP table from the ported paper rows (score.port_flops)
    val_split: bool = False              # the model table's val_split: a held-out validation split (val_images)
    fit_data: str = "train_pool"         # "val" on the copy of on_val(), "testa" on the copy of on_testa()
    out_dir: Path | None = None          # capture --native_out: every file of the adapter under this dir instead of its
    #                                      report dir (a verification run)
    view = None                          # a views.View on a view's adapter copy (cvp.pipeline.views), else None

    @property
    def check_every(self) -> int | None:
        """Fit examples between two holdout checks of a fit (None: at every epoch end): fitting.ES_EVERY at call
        time, unless a subclass sets its own."""
        from cvp.pipeline import fitting
        return fitting.ES_EVERY

    @property
    def fit_draws(self) -> int:
        """Readout draws of a twin fit: twin.N_DRAWS at call time, unless a subclass sets its own."""
        from cvp.pipeline.methods import twin
        return twin.N_DRAWS

    # ── model ────────────────────────────────────────────────────────────────

    def load(self, seed: int, dev: torch.device):
        raise NotImplementedError

    def load_map(self, seed: int, dev: torch.device) -> torch.nn.Module:
        return self.load(seed, dev)[0]

    def checkpoint(self, seed: int) -> Path:
        raise NotImplementedError

    def sampler(self, post, dev: torch.device, rng: str | None = None):
        """The FlatSampler of load()[1] (see `posterior`); rng None: config.sampler_rng() (config.NOISE)."""
        from cvp.sampling import FlatSampler
        rng = rng or config.sampler_rng()
        if self.posterior in ("ivon", "ivon2"):
            return FlatSampler.from_optimizer(post, dev, rng)
        if self.posterior == "var_params":
            return FlatSampler.from_named_variances(post.model, post.variances, dev, rng)
        raise NotImplementedError(f"{self.model}: posterior {self.posterior!r} has no in-process sampler here")

    def twin_sampler(self, twin, variances: dict, seed: int, dev: torch.device):
        """The sampler of a twin run as the MAP network in mean_forward_mode (variances: its harvested *_var,
        variances_from_var_params): a FlatSampler on them."""
        from cvp.sampling import FlatSampler
        return FlatSampler.from_named_variances(twin, variances, dev, config.sampler_rng())

    def port(self, seed: int, dev: torch.device) -> None:
        raise NotImplementedError(f"{self.model}: no port step (its captures are the pipeline's own)")

    def adopt_fit(self, seed: int, method: str) -> tuple[dict | None, str] | None:
        return None

    def readout_kind(self) -> str:
        """After configure(): "sampled" (the twin's sampled softmax) or "probit" (its closed form)."""
        from cvp.models.cvp.config import FinalSoftmaxApproximation, config as cvp_config
        return "sampled" if cvp_config.final_softmax_method == FinalSoftmaxApproximation.SAMPLING else "probit"

    def probit(self, pair) -> torch.Tensor:
        """The closed-form predictive of a logit ParamPair under the configured rules (readout_kind "probit")."""
        from cvp.models.cvp.readout import final_softmax
        return final_softmax(pair)

    def stored_source(self, seed: int, method: str) -> str | None:
        return None

    def stored_predictive(self, seed: int, method: str) -> dict:
        raise NotImplementedError(f"{self.model}: no stored predictives")

    def stored_fit_source(self, seed: int, method: str) -> str | None:
        return None

    def stored_fit(self, seed: int, method: str) -> dict:
        raise NotImplementedError(f"{self.model}: no stored fits")

    def student_net(self, seed: int, dev: torch.device) -> torch.nn.Module:
        return self.load_map(seed, dev)

    def map_logits(self, seed: int, split: str) -> torch.Tensor | None:
        """Stored MAP logits of split "pool" (every pool row) or "test", where the network cannot load here (the
        LLMs); None: map_t / map_vs / score run the MAP network."""
        return None

    # ── data ─────────────────────────────────────────────────────────────────

    def train_images(self, seed: int) -> Dataset:
        raise NotImplementedError

    def test_images(self, seed: int) -> Dataset:
        raise NotImplementedError

    def pool(self, seed: int) -> Indexed:
        return Indexed(self.train_images(seed))

    def test_set(self, seed: int) -> Indexed:
        return Indexed(self.test_images(seed))

    def test_ids(self, seed: int) -> np.ndarray:
        return np.arange(len(self.test_images(seed)), dtype=np.int64)

    def val_images(self, seed: int) -> Dataset:
        """The held-out validation split (x, y) of a model with val_split."""
        raise NotImplementedError(f"{self.model}: no validation images here")

    def on_val(self) -> "ModelAdapter":
        """A shallow copy whose pool is the held-out validation split: the fits read all its rows, split 80 / 20 (the
        base fit_split), and its own MC teacher (val_teacher_path); no stored pool logits. Raises ValueError on a model
        without a validation split (val_split False: e.g. a trainval checkpoint generation): there is no fallback."""
        if not self.val_split:
            raise ValueError(f"{self.model}: no held-out validation split (model table val_split): no fit on val")
        out = copy.copy(self)
        out.fit_data, out.fit_n, out.teacher = "val", "all", None
        out.pool = lambda seed: Indexed(self.val_images(seed))
        out.fit_split = partial(ModelAdapter.fit_split, out)
        out.own_teacher_path = self.val_teacher_path
        out.map_logits = lambda seed, split: None if split == "pool" else self.map_logits(seed, split)
        return out

    def on_testa(self) -> "ModelAdapter":
        """A shallow copy whose pool is the test set and whose fit split is half A of it (halve_test), split 80 / 20
        (SPLIT_SEED) as fit_split splits a pool; its fits read the test reference as the teacher (methods.base
        RefTeacher). fit_n stays the pool's: it is the caps' reference, so a budget fit on half A at N has the cap of
        the pool's fit at N."""
        out = copy.copy(self)
        out.fit_data = "testa"
        out.pool = self.test_set

        def split(seed: int) -> tuple[np.ndarray, np.ndarray]:
            a = halve_test(len(self.test_set(seed)))[0]
            perm = np.random.default_rng(SPLIT_SEED).permutation(a)
            n_hold = round(len(a) * HOLDOUT)
            return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])
        out.fit_split = split
        out.map_logits = lambda seed, split: None if split == "pool" else self.map_logits(seed, split)
        return out

    def fit_split(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """(fit rows, holdout rows) of the pool: fit_n rows drawn without labels (seeded), split 80/20 (the CNNs'
        fit_split with this adapter's fit_n)."""
        n_train = len(self.pool(seed))
        n = n_train if self.fit_n == "all" else self.fit_n
        perm = np.random.default_rng(SPLIT_SEED).permutation(n_train)[:n]
        n_hold = round(n * HOLDOUT)
        return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])

    def loader(self, ds: Dataset, batch: int, shuffle: bool = False, seed: int = 0) -> DataLoader:
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=g, num_workers=self.num_workers,
            pin_memory=True)

    def rank_loader(self, ds: Dataset, batch: int) -> tuple[DataLoader, int]:
        """(loader, first row) of this rank's contiguous batches of the unsharded loader over ds (ddp.span), the same
        batches; in one process the unsharded loader and 0. Raises when a rank would get no batch."""
        if ddp.world_size() == 1:
            return self.loader(ds, batch), 0
        nb = math.ceil(len(ds) / batch)
        if nb < ddp.world_size():
            raise ValueError(f"{self.model}: {nb} batches of {batch} for {ddp.world_size()} processes")
        b = ddp.span(nb)
        return self.loader(Subset(ds, range(b.start * batch, min(b.stop * batch, len(ds)))), batch), b.start * batch

    # ── twin ─────────────────────────────────────────────────────────────────

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        raise NotImplementedError

    def build_twin(self, seed: int, dev: torch.device, scales):
        raise NotImplementedError

    def sites(self, seed: int) -> list:
        """The twin's scale sites (placement.Site) in log_T order."""
        raise NotImplementedError(f"{self.model}: no twin sites here")

    def make_twin(self, seed: int, dev: torch.device, rules, scales=None, n_draws: int = 1000):
        """The CVP twin under `rules` with trainable `scales` at T = 1. rules: a name of map_sets (configure: the
        global cvp_config) or a MapSet (configure its base, then attach its per-layer rules to the twin)."""
        from cvp.models.cvp.config import MapSet, attach
        if not isinstance(rules, MapSet):
            self.configure(rules, n_draws)
            return self.build_twin(seed, dev, scales)
        self.configure(rules.base, n_draws)
        return attach(self.build_twin(seed, dev, scales), rules)

    def temperature_state(self, twin) -> dict:
        from cvp.pipeline.convert import ConvertedTwin
        if isinstance(twin, ConvertedTwin):
            return twin.vector_state()
        return {k: v.detach().cpu().clone() for k, v in twin.state_dict().items() if k.startswith("log_T")}

    def load_temperatures(self, twin, state: dict) -> None:
        """Fitted scales into a twin: a temperature_state dict, or {position index: log_T} (Streamlining's scalar)."""
        from cvp.pipeline.convert import ConvertedTwin
        if isinstance(twin, ConvertedTwin):
            twin.load_temperatures(state)
            return
        with torch.no_grad():
            for k, v in state.items():
                if isinstance(k, int):
                    twin.log_T[k] = v.reshape(()).to(twin.log_T.device)
                    continue
                dest = twin.state_dict()[k]
                if dest.shape != v.shape:
                    raise RuntimeError(f"{k}: fitted {tuple(v.shape)}, twin {tuple(dest.shape)}")
                dest.copy_(v)

    # ── paths ────────────────────────────────────────────────────────────────

    def dir(self) -> Path:
        return REPO / reports.REPORT_DIRS[self.model] if self.out_dir is None else self.out_dir

    def teacher_path(self, seed: int) -> Path:
        """The train teacher the fits read: the model table's `teacher` file in dir(), else own_teacher_path."""
        return self.dir() / self.teacher.format(seed=seed) if self.teacher else self.own_teacher_path(seed)

    def own_teacher_path(self, seed: int) -> Path:
        """The train teacher this adapter's capture (or port) writes."""
        return self.dir() / f"teacher_train_seed{seed}_mc{self.teacher_draws}.npz"

    def val_teacher_path(self, seed: int) -> Path:
        """The MC teacher over the validation split (capture --steps val_teacher), which the fits on val read."""
        return self.dir() / f"teacher_val_seed{seed}_mc{self.teacher_draws}.npz"

    def testref_path(self, seed: int) -> Path:
        return self.dir() / f"test_ref_seed{seed}_mc{self.ref_draws}.npz"

    def curve_path(self, seed: int) -> Path:
        return self.dir() / f"test_ref_seed{seed}_mc{self.ref_draws}_curve.json"

    def curve_key(self) -> str:
        """The curve json's key that holds {m: row} ("curve")."""
        return "curve"

    def draws_path(self, seed: int) -> Path:
        return self.dir() / f"test_ref_seed{seed}_mc{self.ref_draws}_draws.npz"

    def indep_curve_path(self, seed: int) -> Path:
        """capture --steps curve's json (reports.INDEP_CURVE; its block scalars in the .npz of the same stem)."""
        return self.dir() / reports.INDEP_CURVE.format(seed=seed, mc=self.ref_draws)

    def fit_path(self, seed: int, method: str, folder: Path | None = None) -> Path:
        """fit_<method>_seed<N>.pt in folder (default: the report dir), or the fit file there under an old name of the
        method (cvp.evaluation.names.old_stems) when only that one exists; two old files raise."""
        folder = self.dir() if folder is None else folder
        path = folder / f"fit_{method}_seed{seed}.pt"
        if path.exists():
            return path
        old = [q for o in names.old_stems(method) if (q := folder / f"fit_{o}_seed{seed}.pt").exists()]
        if len(old) > 1:
            raise RuntimeError(f"{self.model} seed {seed} {method}: fit files under several old names {old}")
        return old[0] if old else path

    def paths(self, seed: int) -> dict:
        """Every file of one seed, by role."""
        return {"teacher": self.teacher_path(seed), "test_ref": self.testref_path(seed), "curve": self.curve_path(seed),
            "draws": self.draws_path(seed), "report": reports.report_path(self.model, seed),
            "predictions": reports.predictions_path(self.model, seed),
            **{f"fit_{a}": self.fit_path(seed, a) for a in self.methods if a in FITTED_METHODS}}

    def resources(self) -> Resources:
        return self.resources_


BUDGET_METHODS = ("cvp", "streamlining", "bdk", "ledd", "pend2", "map_T", "map_VS")   # the budget group's paper methods
FITTED_METHODS = ("map_T", "map_VS", "cvp", "streamlining", "bdk", "ledd", "pend2")   # paper methods with a fit file


def write_maps(layernorm: str, activation: str, attention: str = "value_only", **fields) -> None:
    """The spec and ViT families' moment maps on the global cvp_config: LayerNorm, activation and attention maps and
    `fields` (any other MapConfig field, as its value)."""
    from cvp.models.cvp.config import (
        ActivationMethod,
        AttentionVarianceStrategy,
        LayerNormMethod,
        config as cvp_config,
    )
    cvp_config.attention_strategy = AttentionVarianceStrategy(attention)
    cvp_config.layernorm_method = LayerNormMethod(layernorm)
    cvp_config.activation_method = ActivationMethod(activation)
    for k, v in fields.items():
        setattr(cvp_config, k, v)
