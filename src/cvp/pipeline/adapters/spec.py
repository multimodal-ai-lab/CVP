"""The spec family: fine-tuned models described by a SpecModel, served by the generic SpecAdapter.

vit_calib.py (the CIFAR ViTs), vlm.py (BEiT-3 NLVR2, ViLT / BEiT-3 VQAv2) and laplace.py (the KFAC Laplace ViT-B/16)
each set one SpecModel; nothing here is model-specific. The model code is the twin module cvp.models.twins.<name>,
and the data are the SpecModel's pool and test_set (adapters/spec_data.py). The SpecAdapter docstring lists what it
serves.
"""
import copy
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from cvp.evaluation import heads
from cvp.pipeline import cli, placement as P, provenance as PV, tolerance as TOL
from cvp.pipeline.adapters.base import (
    Indexed,
    Inputs,
    MCCapture,
    ModelAdapter,
    NamedVariances,
    Resources,
    pick,
    write_maps,
)
from cvp.pipeline.config import REPO

RULES = {"cvp": ("mf", "exact", "sampling"), "streamlining": ("linear", "delta", "probit")}
_CIFAR = {"attention_score_tier": 2, "attention_value_covariance": False, "mean_forward_mode": False}
_BEIT3 = {"activation_chunk": None, "final_softmax_chunk": None}   # no chunk loops: torch.compile unrolls them and
#   BEiT-3's train step then compiles for hours
MAPS = {"calib_spec_cifar10": _CIFAR, "calib_spec_cifar100": _CIFAR, "calib_spec_viltvqa": {"attention_score_tier": 2},
    "calib_spec_beitnlvr2": _BEIT3, "calib_spec_beitvqa": _BEIT3}   # each family's map fields beside RULES
LAYOUTS = {"calib_spec_cifar10": "11n+4", "calib_spec_cifar100": "10n+4", "calib_spec_beitnlvr2": "beitnlvr2",
    "calib_spec_viltvqa": "viltvqa", "calib_spec_beitvqa": "beitvqa"}   # sites(): the spec's scale layout
LABEL_KEYS = ("labels", "question_ids", "__true_id__")   # item keys that are not model inputs
STUDENTS = {   # spec -> (LoRA patterns, student head): distill_lora_<model>.py's PLACEMENTS["all"], its Student's head
    "calib_spec_cifar10": (("attn.qkv", "attn.proj", "ffn.fc1", "ffn.fc2", "head"), "head"),
    "calib_spec_cifar100": (("attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj", "mlp.fc1",
        "mlp.fc2", "classifier"), "classifier"),
    "calib_spec_beitnlvr2": (("query_proj", "key_proj", "value_proj", "out_proj", "fc1", "fc2", "classifier.dense1",
        "classifier.dense2"), "classifier.dense2"),
    "calib_spec_viltvqa": (("attention.attention.query", "attention.attention.key", "attention.attention.value",
        "attention.output.dense", "intermediate.dense", "output.dense", "pooler.dense", "classifier.0", "classifier.3"),
        "classifier.3"),
    "calib_spec_beitvqa": (("query_proj", "key_proj", "value_proj", "out_proj", "fc1", "fc2", "pooler.dense",
        "classifier.0", "classifier.3"), "classifier.3"),
}


@dataclass(frozen=True)
class SpecModel:
    """One spec model: what its scripts hard-coded."""
    spec: str                    # calib_spec_<name>: the family key (twin module cvp.models.twins.<name>, LAYOUTS)
    tree: str                    # results tree of today's fits (<tree>/seed<N>/test_samples/<name>_T.npz)
    n_classes: int
    test_captures: Callable      # seed -> (MCCapture, ...): the stored MC test captures; the reference is
    #                              pick(them, ref_draws) (SpecAdapter.test_capture; the draws: the model table's)
    train_captures: Callable     # seed -> (MCCapture, ...): the stored train teachers (a file or its shards); the
    #                              teacher is pick(them, teacher_draws) (the pool's teacher files, the port)
    reference_kind: str          # "draws" ([N, S, K] probs) / "mean" (mean_probs + mean_sample_entropy) / "pipeline"
    #                              (already the pipeline's keys) / "vqa" (the mean probs + its mi, sorted by question id)
    test: str                    # "positional" (test_set in order) / "vqa_subset" (test_set sorted by question id)
    pool: Callable               # spec_data's <name>_pool: (seed, teacher files) -> (fit rows then holdout rows, n_fit)
    test_set: Callable           # spec_data's <name>_test: seed -> the test set
    n_test: int | None = None    # test="vqa_subset": the questions of the test captures (their _n<n_test>)
    head: str = "softmax"
    vlm: bool = False
    draw_chunk: int = 100
    mc_batch: int = 64
    score_batch: int = 64
    fit_batch: int = 64          # the twin fits' batch x accum (effective 256; BEiT-3 VQA 16 x 16 for memory)
    accum: int = 4
    epoch_cap: int = 20          # today's CVP fit cap at n = 10000
    stored_students: bool = True   # False: the students are fitted by the pipeline (fit_<method>_seed<N>.pt), not read
    #                                from saved runs
    students: dict = field(default_factory=dict)   # {method: run}: the stored students' runs score reads ({mc}: the
    #                              teacher's draws; {}: the ported report's paper rows' runs)
    moments: Callable | None = None   # (seed, teacher draws) -> (repo-relative file, "dataset" | "pool": its
    #                              question_id holds dataset ids or pool rows): the logit moments and the official
    #                              statistic that the train capture lacks (teacher_moments), or None
    curve: str | None = None     # port: the MC-m curve json ({seed}, {mc}; {"mc_samples", "curve"}) against the
    #                              reference, its mc_reference computed by score from the reference (None: the ported
    #                              report's)
    resources: Resources = field(default_factory=lambda: Resources(1, 40, {"capture": 7200, "fit": 3600,
        "map_t": 600, "map_vs": 600, "score": 3600}))
    twin_globals: dict = field(default_factory=dict)   # the twin module's globals of this model (checkpoints,
    #                              posterior)
    checkpoint: str | None = None   # the repo-relative checkpoint file ({seed}) where the twin reads one file;
    #                              None: the model folder results/<tree>/seed<N> stands for it


class SpecItems(Dataset):
    """(x, y) of a transformed HF dataset in `order`: x the pixel tensor, or the VLM's Inputs. `batched`: the
    DataLoader fetches a batch through one call of the dataset's batched transform (__getitems__), as the specs' own
    loaders do: ViLT's processor resizes to a shortest edge and pads the images of one batch to a common size, so
    item by item they differ in size and the default collate cannot stack them."""

    def __init__(self, ds, vlm: bool, order: np.ndarray | None = None, batched: bool = False):
        self.ds, self.vlm, self.batched = ds, vlm, batched
        self.order = np.arange(len(ds)) if order is None else np.asarray(order)

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int):
        d = self.ds[int(self.order[i])]
        if self.vlm:
            return Inputs({k: v for k, v in d.items() if k not in LABEL_KEYS}), d["labels"]
        return d["pixel_values"], d["labels"]

    def __getitems__(self, idx: list) -> list:
        if not self.batched:
            return [self[i] for i in idx]
        d = self.ds[[int(self.order[i]) for i in idx]]
        x = {k: v for k, v in d.items() if k not in LABEL_KEYS}
        return [(Inputs({k: v[j] for k, v in x.items()}), d["labels"][j]) for j in range(len(idx))]


def raw_ids(ds) -> np.ndarray:
    """The stable id of every row of a transformed HF dataset, read from its raw columns (no transform runs):
    spec_data.TRUE_ID where the pool added it, else VQAv2's question_id."""
    raw = ds.with_format(None)
    col = "__true_id__" if "__true_id__" in raw.column_names else "question_id"
    if col not in raw.column_names:
        raise KeyError(f"no id column in {raw.column_names}")
    return np.asarray(raw[col], dtype=np.int64)


class MeanNet(nn.Module):
    """The VLMs' MAP network: the converted twin in mean_forward_mode, x -> logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        from cvp.models.cvp.config import config as cvp_config
        cvp_config.mean_forward_mode = True
        try:
            pair = self.model(x)
        finally:
            cvp_config.mean_forward_mode = False
        return pair.mean


class StudentNet(nn.Module):
    """The students' network: the spec's plain mean model (make_mean_model), x -> its forward_logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_logits(x)


class SpecAdapter(ModelAdapter):
    """The adapter of one spec model, configured by its SpecModel; nothing here is model-specific.

        model       the CIFAR ViTs: the plain network and its variances (the twin module's load_base_state); the
                    VLMs: the converted twin under the cvp rules in mean_forward_mode (logits = pair.mean) and its
                    *_var parameters (posterior "var_params" either way)
        twin        the converter's twin (the sub-tiny ViT through torch.fx; the HF ViT-B and the VLMs through
                    convert_hf) under a Placement, or None: the base sites, every scale frozen at T = 1; configure
                    sets the SpecModel's twin_globals, then the rules' moment rules and readout (attention
                    "value_only"); the VQA cvp rules sample the sigmoid
        pool        SpecModel.pool: the n = 10000 fit pool of the CVP fits and its 80/20 split, rows in id order
        test set    the eval set of the MC reference, rows in its order (SpecModel.test)
        port        capture step "port": the stored teacher, reference, draws and MC-m curve in the pipeline's files
        students    the student network is the plain mean model (make_mean_model); the stored paper students
                    (bdk / ledd / pend2) predict from their saved LoRA weights where they exist (stored_fit), else
                    the score step reads their saved test predictive (stored_predictive)

    configure writes the twin module's globals (twin_globals, FINAL_SIGMOID) and cvp_config.
    """
    posterior = "var_params"
    capture_steps = ("port",)
    native = False   # True: the pipeline's own train teacher (capture --steps teacher, the native file name) instead of
    #                  the ported one; capture --native_out sets it for a verification run
    fit_n = 10000
    own_split_budget = True   # _n<N> methods: a nested subset of the fit split below (base.budget_split)
    stored_methods = ("bdk", "ledd", "pend2")
    ported_flops = True

    def __init__(self, model: str, cfg: SpecModel):
        self.model, self.cfg = model, cfg
        if not cfg.stored_students:
            self.stored_methods = ()
        self.head, self.n_classes = cfg.head, cfg.n_classes
        self.mc_batch, self.score_batch, self.draw_chunk = cfg.mc_batch, cfg.score_batch, cfg.draw_chunk
        self.fit_batch, self.accum = cfg.fit_batch, cfg.accum
        self.epoch_caps = {"cvp": cfg.epoch_cap, "streamlining": cfg.epoch_cap}
        self.resources_ = cfg.resources
        if cfg.reference_kind in ("mean", "vqa"):   # today's reference stores no draws: capture.refdraws
            self.capture_steps = ("port", "refdraws")
        self.lora_patterns, head = STUDENTS[cfg.spec]
        self.head_attr = f"model.{head}"   # inside StudentNet
        self._bundle, self._pool, self._test = {}, {}, {}

    @property
    def T(self):
        """The twin module cvp.models.twins.<name>: the model code and the twin's globals."""
        return importlib.import_module(f"cvp.models.twins.{self.cfg.spec.removeprefix('calib_spec_')}")

    # ── model ────────────────────────────────────────────────────────────────

    def checkpoint(self, seed: int) -> Path:
        if self.cfg.checkpoint is not None:
            return REPO / self.cfg.checkpoint.format(seed=seed)
        return REPO / self.cfg.tree / f"seed{seed}"   # the twin resolves its own checkpoint (twin_globals, seed)

    def bundle(self, seed: int):
        if seed not in self._bundle:
            self._bundle = {seed: self.T.load_base_state(seed)}   # one seed's weights at a time
        return self._bundle[seed]

    def load(self, seed: int, dev: torch.device):
        from cvp.sampling import variances_from_var_params
        self.configure("cvp")
        net, vd = self.bundle(seed)
        if self.cfg.vlm:
            twin = self.build_twin(seed, dev, None)
            return MeanNet(twin), NamedVariances(twin, variances_from_var_params(twin))
        net = copy.deepcopy(net).to(dev)
        for p in net.parameters():
            p.requires_grad_(False)
        return net, NamedVariances(net, {k: v.to(dev) for k, v in vd.items()})

    def student_net(self, seed: int, dev: torch.device) -> StudentNet:
        """The twin's plain mean model under the model's twin_globals (configure), frozen: x -> forward_logits,
        with the student head of the spec's STUDENTS entry."""
        self.configure("cvp")
        self.T.DEVICE = str(dev)
        model = self.T.make_mean_model(seed)
        if model is None:
            raise FileNotFoundError(f"{self.model} seed {seed}: no mean model")
        for p in model.parameters():
            p.requires_grad_(False)
        return StudentNet(model).to(dev).eval()

    # ── data ─────────────────────────────────────────────────────────────────

    def pool(self, seed: int) -> Indexed:
        if seed not in self._pool:
            ds, n_fit = self.cfg.pool(seed, self.teacher_sources(seed))
            ids = raw_ids(ds)
            if len(np.unique(ids)) != len(ids):
                raise RuntimeError(f"{self.model} seed {seed}: the pool repeats ids")
            order = np.argsort(ids)
            self._pool[seed] = (Indexed(SpecItems(ds, self.cfg.vlm, order, batched=self.cfg.vlm)), ids[order],
                (np.sort(np.flatnonzero(order < n_fit)), np.sort(np.flatnonzero(order >= n_fit))))
        return self._pool[seed][0]

    def pool_ids(self, seed: int) -> np.ndarray:
        self.pool(seed)
        return self._pool[seed][1]

    def train_images(self, seed: int):
        return self.pool(seed).ds

    def fit_split(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        self.pool(seed)
        return self._pool[seed][2]

    def test_images(self, seed: int):
        if seed not in self._test:
            ds = self.cfg.test_set(seed)
            if self.cfg.test == "vqa_subset":
                ids = raw_ids(ds)
                order = np.argsort(ids)
                self._test[seed] = (SpecItems(ds, True, order, batched=True), ids[order])
            else:
                self._test[seed] = (SpecItems(ds, self.cfg.vlm), np.arange(len(ds), dtype=np.int64))
        return self._test[seed][0]

    def test_ids(self, seed: int) -> np.ndarray:
        self.test_images(seed)
        return self._test[seed][1]

    # ── twin ─────────────────────────────────────────────────────────────────

    def configure(self, rules: str, n_draws: int = 1000) -> None:
        """The rules' moment rules and readout and the model's twin globals on the twin module and cvp_config."""
        ln, act, final = RULES[rules]
        if n_draws != 1000:
            raise ValueError(f"{self.model}: {n_draws} output draws, the specs sample 1000")
        T = self.T
        for k, v in self.cfg.twin_globals.items():
            setattr(T, k, v)
        if self.head == "sigmoid":
            T.FINAL_SIGMOID = "sampling" if final == "sampling" else "probit"
            out = {}
        else:
            from cvp.models.cvp.config import FinalSoftmaxApproximation
            out = {"final_softmax_method": FinalSoftmaxApproximation(final), "final_softmax_samples": n_draws}
        write_maps(ln, act, **MAPS[self.cfg.spec], **out)

    def build_twin(self, seed: int, dev: torch.device, scales):
        """The converter's twin (the sub-tiny ViT through torch.fx, policy VIT; the HF ViT-B, also the Laplace model,
        and the VLMs through convert_hf) under a Placement or None."""
        from cvp.pipeline import convert as V
        if isinstance(scales, P.Placement) and (scales.act != "scale" or scales.shape != "scalar"):
            raise NotImplementedError(f"{self.model}: the spec twins take scalar multiplicative scales only")
        net, vd = self.bundle(seed)
        if self.cfg.vlm:
            from cvp.pipeline.convert_hf import hf_vlm
            twin = V.place_scales(hf_vlm(net, vd).to(dev), scales)
            return twin.tie_modalities() if isinstance(scales, P.Placement) and scales.tie else twin
        net = copy.deepcopy(net).to(dev)
        if self.cfg.spec == "calib_spec_cifar10":
            twin = V.convert(net, vd, V.VIT, torch.zeros(1, 3, 32, 32, device=dev))
        else:
            from cvp.pipeline.convert_hf import hf_vit
            twin = hf_vit(net, vd)
        return V.place_scales(twin, scales)

    def sites(self, seed: int) -> list[P.Site]:
        """The spec's layout (LAYOUTS): the CIFAR ViTs' 5n + 2 / every-layer slots, the VLMs' dual 10N + 5 / every-layer
        slots (depth from the checkpoint's config)."""
        lay = LAYOUTS[self.cfg.spec]
        if lay in ("11n+4", "10n+4"):
            return P.vit_sites(self.T.N_BLOCKS, lay)
        return P.dual_sites(self.bundle(seed)[0].config.num_hidden_layers, lay)

    def load_temperatures(self, twin, state: dict) -> None:
        """ModelAdapter's, without the BEiT-3 vision mask token that stored NLVR2 fits carry (the twins never mask an
        image patch)."""
        super().load_temperatures(twin, {k: v for k, v in state.items()
            if not str(k).startswith("beit3.vision_embedding.mask_token")})

    def readout_kind(self) -> str:
        if self.head != "sigmoid":
            return super().readout_kind()
        return "sampled" if self.T.FINAL_SIGMOID == "sampling" else "probit"

    def probit(self, pair) -> torch.Tensor:
        """The softmax heads: core.final_softmax; the VQA heads: the spec's own probit sigmoid (final_sigmoid under
        FINAL_SIGMOID "probit", sigmoid_moments's closed form)."""
        if self.head != "sigmoid":
            return super().probit(pair)
        if self.T.FINAL_SIGMOID != "probit":
            raise RuntimeError(f"{self.model}: the twin's FINAL_SIGMOID is {self.T.FINAL_SIGMOID!r}, not probit")
        return self.T.final_sigmoid(pair)

    # ── today's files ────────────────────────────────────────────────────────

    def student_run(self, seed: int, method: str) -> str | None:
        """The log name of the run of a student paper method: SpecModel.students', else the ported report's paper row's
        `run`."""
        from cvp.evaluation import reports
        if method in self.cfg.students:
            return self.cfg.students[method].format(mc=self.teacher_draws)
        if not reports.report_path(self.model, seed).exists():
            return None
        rep = reports.load(self.model, seed)
        key = rep["paper_methods"].get(method)
        return None if key is None else rep["methods"][key].get("run")

    def run_file(self, seed: int, method: str, suffix: str) -> Path | None:
        """<tree>/seed<N>/test_samples/<run><suffix> of a stored student method's run, where it exists."""
        run = self.student_run(seed, method) if method in self.stored_methods else None
        f = None if run is None else REPO / self.cfg.tree / f"seed{seed}" / "test_samples" / f"{run}{suffix}"
        return f if f is not None and f.exists() else None

    def stored_file(self, seed: int, method: str) -> Path | None:
        return None if self.view is not None else self.run_file(seed, method, "__test_probs.npz")

    def stored_fit_source(self, seed: int, method: str) -> str | None:
        """The run's saved weights; none on a view that moves the fits (alpha: another posterior)."""
        f = None if self.dir() != ModelAdapter.dir(self) else self.run_file(seed, method, "__lora_state.pt")
        return None if f is None else str(f.relative_to(REPO))

    def stored_fit(self, seed: int, method: str) -> dict:
        """The saved weights as methods.student's fit (saved_student_state)."""
        rel = self.stored_fit_source(seed, method)
        state = saved_student_state(torch.load(REPO / rel, map_location="cpu", weights_only=True))
        return {"state": state, "stored_state": rel, "adopted_from": rel}

    def stored_source(self, seed: int, method: str) -> str | None:
        f = self.stored_file(seed, method)
        return None if f is None else str(f.relative_to(REPO))

    def stored_predictive(self, seed: int, method: str) -> dict:
        """The saved test predictive of a student method (<run>__test_probs.npz): probs, mi, and the L-EDD logit moments
        or the Proxy-EnD2 alpha where stored; padded rows are dropped by question id (first occurrence)."""
        f = self.stored_file(seed, method)
        with np.load(f) as z:
            ids = z["question_id"]
            _, first = np.unique(ids, return_index=True)
            keep = np.sort(first)   # the padded tail repeats ids: each id's first row, in loader order
            out = {k: z[k][keep] for k in ("probs", "mi", "logit_mean", "logit_var", "alpha") if k in z.files}
        return out | {"ids": ids[keep], "source": str(f.relative_to(REPO))}

    # ── the MC configuration (adapters/base.py "MC": the model table's draws and the stored captures) ─────────────────

    def test_capture(self, seed: int, mc: int | None = None) -> MCCapture:
        """The test capture a consumer at mc draws reads (None: the model's ref_draws)."""
        return pick(self.cfg.test_captures(seed), self.ref_draws if mc is None else mc)

    def train_capture(self, seed: int, mc: int | None = None) -> MCCapture:
        """The train teacher (a file or its shards) at mc draws (None: the model's teacher_draws)."""
        return pick(self.cfg.train_captures(seed), self.teacher_draws if mc is None else mc)

    def reference_path(self, seed: int, mc: int | None = None) -> Path:
        cap = self.test_capture(seed, mc)
        if len(cap.files) != 1:
            raise RuntimeError(f"{self.model} seed {seed}: a test reference in {len(cap.files)} shards")
        return cap.paths()[0]

    def reference_key(self, seed: int, mc: int | None = None) -> str:
        """The reference's mean-probs key at mc draws ("probs" or a stored prefix "probs_m<mc>"; "mi" + the same
        suffix holds its MI)."""
        mc = self.ref_draws if mc is None else mc
        return self.test_capture(seed, mc).key(mc)

    def teacher_sources(self, seed: int) -> list[Path]:
        """The train teacher's file, or its shards in row order."""
        return self.train_capture(seed).paths()

    def teacher_key(self, seed: int) -> str:
        return self.train_capture(seed).key(self.teacher_draws)

    def curve_source(self, seed: int) -> str | None:
        return None if self.cfg.curve is None else self.cfg.curve.format(seed=seed, mc=self.ref_draws)

    def own_teacher_path(self, seed: int) -> Path:
        """The port's teacher, teacher_train_seed<N>_mc<D>_ported.npz (native: the capture's own name)."""
        if self.native:
            return super().own_teacher_path(seed)
        return self.dir() / f"teacher_train_seed{seed}_mc{self.teacher_draws}_ported.npz"

    def port(self, seed: int, dev: torch.device) -> None:
        port_spec(self, seed, dev)


def saved_student_state(state: dict) -> dict:
    """A state distill_lora_<model>.py saved (--save_state: the .lora_ and .student_ tensors of its mean model) as
    methods.student's: keys under StudentNet's "model.", the L-EDD head's weight and bias / FIT.HEAD_LR_MULT
    (make_student wraps that head in a ScaledLinear)."""
    from cvp.pipeline import fitting as FIT
    return {f"model.{k}": v / FIT.HEAD_LR_MULT if ".student_std." in k else v for k, v in state.items()}


# ── port: today's captures -> the pipeline's files ───────────────────────────

class TeacherArrays(dict):
    """A stored teacher's arrays, with NpzFile's `.files` (port_spec and source_member_kl read both)."""

    @property
    def files(self) -> list:
        return list(self)


def load_teacher(paths: list[Path]) -> TeacherArrays:
    """One teacher file, or its shards joined: per-row arrays (first dimension = the shard's question_id count)
    concatenated in shard order, every other key (s_samples, prefixes, ...) from the first shard."""
    parts = []
    for path in paths:
        with np.load(path) as z:
            parts.append({k: z[k] for k in z.files})
    rows = [len(q["question_id"]) for q in parts]
    return TeacherArrays({k: np.concatenate([q[k] for q in parts])
        if all(np.ndim(q[k]) and len(q[k]) == n for q, n in zip(parts, rows)) else parts[0][k] for k in parts[0]})


def source_member_kl(z, sel: np.ndarray, path: Path) -> np.ndarray:
    """The official Proxy-EnD2 statistic (heads.member_kl) of a source teacher's rows sel: its `mkl_official`, or
    the `mkl` of a distill_teacher_<model>.py file without it (the official statistic there,
    the MI in older CNN teachers), each checked against the file's own probs_f64 and float32 logit_mean to
    tolerance.FLOAT32; raises otherwise."""
    key = "mkl_official" if "mkl_official" in z.files else "mkl"
    if not {"probs_f64", "logit_mean"} <= set(z.files):
        raise RuntimeError(f"{path.name}: {key} without probs_f64 / logit_mean: cannot check it is the official mkl")
    mkl = z[key][sel].astype(np.float64)
    ref = heads.member_kl(torch.as_tensor(z["probs_f64"][sel], dtype=torch.float64),
        torch.as_tensor(z["logit_mean"][sel], dtype=torch.float64)).numpy()
    d = float(np.abs(mkl - ref).max())
    if not d <= TOL.FLOAT32:
        raise RuntimeError(f"{path.name}: its {key} is not the official Proxy-EnD2 statistic (max |diff| {d:.3g} > "
            f"{TOL.FLOAT32}; the MI?)")
    return mkl


def teacher_moments(path: Path, ids: np.ndarray, probs: np.ndarray) -> dict:
    """The logit moments (with their normalisation) and, where stored, the official Proxy-EnD2 statistic of the rows
    `ids` (the file's question_id) of a teacher capture, for a teacher whose `probs` come from another file.
    moments_absdiff is max |probs - the file's own probs|: float rounding when both hold the same draws, MC noise when
    the file is another sample. Raises when a row or the moments are missing."""
    with np.load(path) as z:
        if not {"logit_mean", "logit_var", "logit_normalisation"} <= set(z.files):
            raise RuntimeError(f"{path.name}: no logit moments with their normalisation")
        row = {int(q): i for i, q in enumerate(z["question_id"])}
        missing = sum(int(q) not in row for q in ids)
        if missing:
            raise RuntimeError(f"{path.name}: {missing} of {len(ids)} teacher rows missing")
        sel = np.array([row[int(q)] for q in ids])
        out = {"logit_mean": z["logit_mean"][sel], "logit_var": z["logit_var"][sel],
            "logit_normalisation": str(z["logit_normalisation"]), "moments_source": str(path.relative_to(REPO)),
            "moments_s_samples": int(z["s_samples"]),
            "moments_absdiff": float(np.abs(probs.astype(np.float64) - z["probs"][sel].astype(np.float64)).max())}
        if "mkl_official" in z.files or "mkl" in z.files:
            out["mkl_official"] = source_member_kl(z, sel, path)
    return out


def _reference(ad: SpecAdapter, seed: int) -> dict:
    """{mean, mean_sample_entropy, labels (dense for VQA), draws or None, ids, s} of the reference
    (ad.test_capture at ad.ref_draws), rows in the adapter's test order."""
    cap, s = ad.test_capture(seed), ad.ref_draws
    (path,) = cap.paths()
    key = cap.key(s)   # raises where the capture holds no s-draw estimate
    with np.load(path) as z:
        if ad.cfg.reference_kind == "draws":
            P = torch.as_tensor(z[key], dtype=torch.float32)
            if P.shape[1] != s:
                raise RuntimeError(f"{path.name}: {P.shape[1]} draws, the configuration says {s}")
            return {"mean": P.mean(1), "ent": heads.entropy(ad.head, P).mean(1), "labels": z["labels"],
                "draws": P.half().numpy(), "path": path, "s": s}
        if ad.cfg.reference_kind == "pipeline":   # already the pipeline's keys (the Laplace references)
            return {"mean": torch.as_tensor(z["mean_probs"]), "ent": torch.as_tensor(z["mean_sample_entropy"]),
                "labels": z["labels"], "draws": z["draws"], "map": z["map_probs"], "path": path, "s": s}
        if ad.cfg.reference_kind == "mean":
            return {"mean": torch.as_tensor(z["mean_probs"]), "ent": torch.as_tensor(z["mean_sample_entropy"]),
                "labels": z["labels"], "draws": None, "path": path, "s": s}
        if int(z["s_samples"]) != cap.draws:
            raise RuntimeError(f"{path.name}: s_samples {int(z['s_samples'])}, the configuration says {cap.draws}")
        order = np.argsort(z["question_id"])
        p = torch.as_tensor(z[key][order], dtype=torch.float32)
        mi = torch.as_tensor(z[cap.key(s, "mi")][order], dtype=torch.float32)
        return {"mean": p, "ent": heads.entropy("sigmoid", p) - mi, "ids": z["question_id"][order], "labels": None,
            "draws": None, "path": path, "key": key, "s": s}


def port_curve(ad: SpecAdapter, seed: int, s: int) -> dict:
    """The curve json of the port: SpecModel.curve's MC-m curve (scored against the reference of s draws; the
    reference's label metrics left to score; the old names and percent values), else today's report's mc_curve and
    mc_reference (the new names)."""
    from cvp.evaluation import reports
    rel = ad.curve_source(seed)
    if rel is not None:
        raw = json.loads((REPO / rel).read_text())
        if raw["mc_samples"] != s:
            raise RuntimeError(f"{rel}: a curve against MC-{raw['mc_samples']}, the reference holds MC-{s}")
        return {"curve": raw["curve"], "mc_reference": {}, "source": rel}
    rep = reports.load(ad.model, seed)
    return {"schema": reports.SCHEMA, "curve": {m: {k: v for k, v in row.items() if k != "flops_rel"}
        for m, row in rep["mc_curve"].items()}, "mc_reference": rep["mc_reference"],
        "source": str(reports.report_path(ad.model, seed).relative_to(REPO))}


@torch.no_grad()
def port_spec(ad: SpecAdapter, seed: int, dev: torch.device) -> None:
    """The teacher (pool rows in id order, probs_f64 from today's float16 / float32 probs; the logit moments and the
    official statistic from the source, else from SpecModel.moments), the test reference (+ map_probs from one MAP
    pass, + the sparse VQA labels), the stored draws where today's reference holds them, and the curve json
    (port_curve)."""
    dest = ad.own_teacher_path(seed)
    if not dest.exists():
        ids = ad.pool_ids(seed)
        srcs = ad.teacher_sources(seed)
        z = load_teacher(srcs)
        row = {int(q): i for i, q in enumerate(z["question_id"])}
        missing = [q for q in ids if int(q) not in row]
        if missing:
            raise RuntimeError(f"{ad.model} seed {seed}: {len(missing)} pool ids not in the teacher")
        sel = np.array([row[int(q)] for q in ids])
        key = ad.teacher_key(seed)
        probs = z[key][sel]
        f64 = z["probs_f64"][sel] if key == "probs" and "probs_f64" in z.files else probs
        extra = {k: z[k][sel] for k in ("logit_mean", "logit_var") if k in z.files}   # the students' targets
        if extra:
            extra["logit_normalisation"] = str(z["logit_normalisation"])
        if "mkl_official" in z.files or "mkl" in z.files:
            extra["mkl_official"] = source_member_kl(z, sel, srcs[0])
        inputs = {f"source{i}": f for i, f in enumerate(srcs)}
        if not extra and ad.cfg.moments is not None:
            path, keyed = ad.cfg.moments(seed, ad.teacher_draws)
            extra = teacher_moments(REPO / path, ids if keyed == "dataset" else np.arange(len(ids)), probs)
            inputs["moments"] = REPO / path
        if "mean_entropy" in z.files:
            extra["mean_sample_entropy"] = z["mean_entropy"][sel]
        cli.save_npz(dest, question_id=np.arange(len(ids), dtype=np.int64), dataset_id=ids,
            probs=probs.astype(np.float32), probs_f64=f64.astype(np.float64), **extra, teacher_key=key,
            source=",".join(str(f.relative_to(REPO)) for f in srcs), provenance=json.dumps(PV.record("port.teacher",
            {"seed": seed}, None, inputs, {"teacher": ad.teacher_draws}, {"teacher_key": key})))
        print(f"port: {dest.name} ({len(ids)} pool rows)", flush=True)
    if ad.testref_path(seed).exists():
        print(f"port: {ad.testref_path(seed).name} exists, skipping", flush=True)
        return
    ref = _reference(ad, seed)
    test_ids = ad.test_ids(seed)
    if "ids" in ref and not np.array_equal(ref["ids"], test_ids):
        raise RuntimeError(f"{ad.model} seed {seed}: the reference's question ids differ from the test set's")
    net = ad.load_map(seed, dev)
    maps, ys = [], []
    for x, y in ad.loader(ad.test_images(seed), ad.mc_batch):
        maps.append(heads.probs(ad.head, net(x.to(dev, non_blocking=True)).float()).cpu())
        ys.append(y)
    p_map, y = torch.cat(maps), torch.cat(ys)
    if "map" in ref:   # tolerance.probs_tol: the reference file's GPU type against this one, or the model's override
        tol = TOL.probs_tol(ad.model, TOL.regime(TOL.file_gpu(ref["path"]), TOL.device_gpu(dev)), "port_map")
        d = np.abs(ref["map"] - p_map.numpy()).max()
        if not d <= tol:
            raise RuntimeError(f"{ad.model} seed {seed}: the MAP differs from {ref['path'].name}'s map_probs by "
                f"{d:.3g} > {tol}")
    labels = {}
    if ad.head == "sigmoid":
        idx, score = heads.sparse_labels(y)
        labels = {"labels": idx, "label_scores": score}
    else:
        if not np.array_equal(ref["labels"], y.numpy()):
            raise RuntimeError(f"{ad.model} seed {seed}: the test labels differ from {ref['path'].name}'s")
        labels = {"labels": y.numpy().astype(np.int64)}
    prov = PV.record("port.test", {"seed": seed}, None, {"reference": ref["path"], **PV.checkpoint(ad, seed)},
        {"reference": ref["s"]}, {"mc_batch": ad.mc_batch})
    cli.save_npz(ad.testref_path(seed), question_id=test_ids, **labels, mean_probs=ref["mean"].numpy(),
        mean_sample_entropy=ref["ent"].numpy(), map_probs=p_map.numpy(), s_samples=ref["s"],
        source=str(ref["path"].relative_to(REPO)), provenance=json.dumps(prov))
    if ref["draws"] is not None:
        cli.save_npz(ad.draws_path(seed), question_id=test_ids, labels=labels["labels"], draws=ref["draws"],
            mean_probs=ref["mean"].numpy(), mean_sample_entropy=ref["ent"].numpy(), s_samples=ref["draws"].shape[1],
            source=str(ref["path"].relative_to(REPO)), provenance=json.dumps(prov))
    curve = port_curve(ad, seed, ref["s"])
    curve["provenance"] = PV.record("port.curve", {"seed": seed}, inputs={"source": REPO / curve["source"]})
    ad.curve_path(seed).write_text(json.dumps(curve, indent=1))
    print(f"port: {ad.testref_path(seed).name}, {ad.curve_path(seed).name}"
        f"{', ' + ad.draws_path(seed).name if ref['draws'] is not None else ' (no stored draws: capture them)'}",
        flush=True)
