"""The model inventory: what exists for every model and seed, one table per model.

It reads only file metadata: existence, the reports' json, npz member lists and fit-file headers; it loads no network.
Per seed it lists the inputs the methods read (INPUTS), the spec captures that pick() resolves, the GPU type where
recorded, and per paper method the source a score reads. EXCEPTIONS declares known absences, each with a reason; every
other absence is a gap. The per-model tolerances (tolerance.OVERRIDES) are listed too.

    uv run -m cvp.pipeline.inventory                       # every model: the markdown table, exceptions, gaps
    uv run -m cvp.pipeline.inventory --models cifar10_resnet20_ivon --seeds 0
"""
import json
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cvp.evaluation import names, reports
from cvp.model_table import MODELS, S5
from cvp.pipeline import adapters, cli
from cvp.pipeline.adapters.base import FITTED_METHODS, ModelAdapter, pick
from cvp.pipeline.tolerance import OVERRIDES, UNRECORDED_GPU, gpu_short, stored_gpu

INPUTS = ("network", "teacher", "test_ref", "curve", "draws", "report")


@dataclass(frozen=True)
class Exempt:
    """A declared absence: `parts` ("source": no fit file / stored predictive; "row": no paper row) of `methods` on
    `seeds` of `model`, why, and the date it was recorded."""
    model: str
    seeds: tuple
    methods: tuple
    parts: tuple
    why: str
    date: str

    def covers(self, model: str, seed: int, method: str, part: str) -> bool:
        return model == self.model and seed in self.seeds and method in self.methods and part in self.parts


SPEC_NO_VS = {m: MODELS[m].seeds for m in ("cifar100_vitb16_ivon", "nlvr2_beit3_ivon", "cifar100_vitb16_laplace")}
#                                                                     the spec models' seeds without MAP + VS
LLM_SEEDS = {m: row.seeds for m, row in MODELS.items() if row.family == "llm"}
T1_ROWS = "T = 1 rows not ported"
RN50_FITS = "paper rows from the published calibrate.py tree, no fit files here (adopted as " \
    "stored methods)"
EXCEPTIONS = (
    *(Exempt(m, s, ("map_VS",), ("source", "row"), "MAP + VS never ran on the spec models", "2026-11-17") for m, s in SPEC_NO_VS.items()),
    *(Exempt(m, S5, ("map_VS",), ("row",), "fitted and scored, but a missing paper row cannot be "
        "added to a stored report", "2026-11-18")
        for m in ("resisc45_vitb16_ivon", "dtd_vitb16_last2_ivon", "resisc45_vitb16_last2_ivon")),
    Exempt("imagenet_resnet50_ivon", (0,), ("cvp", "ledd", "pend2"), ("source",), RN50_FITS, "2026-11-18"),
    Exempt("imagenet_resnet50_ivon", (1, 2, 3, 4), ("cvp", "streamlining", "bdk", "ledd", "pend2"), ("source",),
        RN50_FITS, "2026-11-18"),
    Exempt("nlvr2_beit3_ivon", (2, 3, 4, 5), ("cvp_k1",), ("row",), T1_ROWS, "2026-11-17"),
    *(Exempt(m, s, ("cvp", "cvp_k1", "streamlining", "streamlining_k1", "bdk", "ledd", "pend2"), ("source",),
        "no `predictives_seed<N>.npz`: the network methods need a Llama-2-7B pass per seed in the LLM venvs, "
        "--save_predictives", "2026-11-18")
        for m, s in LLM_SEEDS.items()),
    Exempt("obqa_llama2_lora_ivon", (21, 42, 87), ("cvp_k1", "streamlining_k1"), ("row",), T1_ROWS, "2026-11-17"),
    Exempt("obqa_llama2_lora_blob", (1, 2, 3), ("cvp_k1", "streamlining_k1"), ("row",), T1_ROWS, "2026-11-17"),
    Exempt("arcc_llama2_lora_ivon", (21, 42, 87), ("streamlining_k1",), ("row",), T1_ROWS, "2026-11-17"),
    Exempt("arcc_llama2_lora_ivon", (42, 87), ("cvp_k1",), ("row",), T1_ROWS, "2026-11-17"),
    Exempt("arcc_llama2_lora_blob", (1, 2, 3), ("streamlining_k1",), ("row",), T1_ROWS, "2026-11-17"),
    Exempt("arcc_llama2_lora_blob", (2, 3), ("cvp_k1",), ("row",), T1_ROWS, "2026-11-17"),
)


@dataclass
class Cell:
    """One paper method on one seed: its source ("f" fit file, "s" stored predictive, "n" the network, "" none), whether
    THE report has its paper row, and the exceptions that cover what is absent."""
    source: str
    row: bool
    exempt: tuple = ()

    def absent(self) -> tuple:
        return tuple(p for p, ok in (("source", self.source), ("row", self.row)) if not ok)

    def code(self) -> str:
        """`fr` / `sr` / `nr` complete; `-` marks an absent part, then `E` (declared) or `!` (a gap)."""
        flag = "" if not self.absent() else " E" if len(self.exempt) else " !"
        return f"{self.source or '-'}{'r' if self.row else '-'}{flag}"


@dataclass
class SeedState:
    seed: int
    missing: list                                   # INPUTS without their file (and absent picked captures)
    captures: list = field(default_factory=list)    # spec models: {split, files, draws, exists, picked}
    gpus: dict = field(default_factory=dict)        # where (teacher, fit:<method>, row:<method>, ...) -> GPU type
    methods: dict = field(default_factory=dict)        # paper method -> Cell


@dataclass
class Entry:
    model: str
    head: str
    teacher_draws: int
    ref_draws: int
    methods: tuple
    seeds: dict                                     # seed -> SeedState


def fit_gpu(path: Path) -> str | None:
    """The `gpu` field of a torch.save'd fit dict, from its pickle alone (tensors and torch objects become None)."""
    class Header(pickle.Unpickler):
        def persistent_load(self, pid):
            return None

        def find_class(self, module, name):
            if (module, name) == ("torch.torch_version", "TorchVersion"):
                return str                          # a str subclass, rebuilt by NEWOBJ
            return (lambda *a, **k: None) if module.startswith("torch") else super().find_class(module, name)

    with zipfile.ZipFile(path) as z:
        rec = Header(z.open(next(n for n in z.namelist() if n.endswith("/data.pkl")))).load()
    return rec.get("gpu") if isinstance(rec, dict) else None


def capture_gpus(ad: ModelAdapter, seed: int) -> dict:
    """{role: GPU} of the stored captures: the GPU that tolerance.STORED_GPU names, else UNRECORDED_GPU where this
    adapter captures natively."""
    out = {}
    native = {"teacher": "teacher" in ad.capture_steps, "test_ref": "test" in ad.capture_steps,
        "draws": "test" in ad.capture_steps}
    for role, own in native.items():
        p = cli.input_path(ad, seed, role)
        gpu = stored_gpu(p)
        if (gpu or own) and p.exists():
            out[role] = gpu or UNRECORDED_GPU
    return out


def spec_captures(ad: ModelAdapter, seed: int, state: SeedState) -> None:
    """A spec SpecModel's catalogs into state.captures; the GPUs the MC-256 completion recorded; a picked capture without its
    files into state.missing."""
    for split, catalog, draws in (("train", ad.cfg.train_captures, ad.teacher_draws),
            ("test", ad.cfg.test_captures, ad.ref_draws)):
        caps = catalog(seed)
        chosen = pick(caps, draws)
        for c in caps:
            exists = all(p.exists() for p in c.paths())
            state.captures.append({"split": split, "files": c.files, "draws": c.draws, "exists": exists,
                "picked": c is chosen})
            if c is chosen and not exists:
                state.missing.append(f"{split} capture {c.files[0]}")
            if exists and len(c.files) == 1:
                with np.load(c.paths()[0]) as z:
                    if "gpus" in z.files:
                        state.gpus[f"{split} capture"] = ", ".join(sorted({gpu_short(g) for g in z["gpus"]}))


def entry(model: str, seeds=None) -> Entry:
    """The inventory of one model (its adapter's seeds, or those of `seeds` it knows)."""
    from cvp.pipeline.adapters.spec import SpecAdapter
    ad = adapters.get(model)
    out = Entry(model, ad.head, ad.teacher_draws, ad.ref_draws, ad.methods, {})
    for seed in (s for s in ad.seeds if seeds is None or s in seeds):
        st = SeedState(seed, [r for r in INPUTS if not cli.input_path(ad, seed, r).exists()])
        st.gpus = capture_gpus(ad, seed)
        if isinstance(ad, SpecAdapter):
            spec_captures(ad, seed, st)
        report_file = reports.report_path(model, seed, reports.VARIANT)
        rep = names.report(json.loads(report_file.read_text())) if report_file.exists() else \
            {"paper_methods": {}, "methods": {}}
        for method in ad.methods:
            if method in ad.stored_methods:   # its saved weights (ad.stored_fit_source) count as a fit file
                src = "f" if ad.stored_fit_source(seed, method) is not None else \
                    "s" if ad.stored_source(seed, method) is not None else ""
            elif method in FITTED_METHODS:
                src = "f" if ad.fit_path(seed, method).exists() else ""
            else:
                src = "n" if "network" not in st.missing else ""
            if src == "f" and method not in ad.stored_methods and (g := fit_gpu(ad.fit_path(seed, method))):
                st.gpus[f"fit:{method}"] = gpu_short(g)
            key = rep["paper_methods"].get(method)
            for k in ("gpu", "fit_gpu"):
                if key is not None and rep["methods"][key].get(k):
                    st.gpus[f"row:{method}" + ("" if k == "gpu" else ":fit")] = gpu_short(rep["methods"][key][k])
            cell = Cell(src, key is not None)
            cell.exempt = tuple(e for e in EXCEPTIONS if any(e.covers(model, seed, method, p) for p in cell.absent()))
            st.methods[method] = cell
        out.seeds[seed] = st
    return out


def gaps(e: Entry) -> list[str]:
    """Every absence no exception declares: missing inputs, and method parts not covered."""
    out = []
    for s, st in e.seeds.items():
        out += [f"{e.model} seed {s}: no {m}" for m in st.missing]
        for method, c in st.methods.items():
            open_ = [p for p in c.absent() if not any(x.covers(e.model, s, method, p) for x in c.exempt)]
            if open_:
                out.append(f"{e.model} seed {s} {method}: no {' / '.join(open_)}")
    return out


def stale(entries: list[Entry]) -> list[Exempt]:
    """Exceptions on the listed (model, seed)s that cover nothing any more (their files have landed)."""
    used = {id(x) for e in entries for st in e.seeds.values() for c in st.methods.values() for x in c.exempt}
    listed = {(e.model, s) for e in entries for s in e.seeds}
    return [x for x in EXCEPTIONS if any((x.model, s) in listed for s in x.seeds) and id(x) not in used]


def gpu_summary(gpus: dict) -> str:
    """Per GPU type: the captures and fits recorded on it, and how many report rows."""
    by = {}
    for where, g in gpus.items():
        by.setdefault(g, []).append(where)
    parts = []
    for g, ws in sorted(by.items()):
        rows = sum(w.startswith("row:") for w in ws)
        items = sorted(w for w in ws if not w.startswith("row:")) + ([f"{rows} row{'s' * (rows > 1)}"] if rows else [])
        parts.append(f"{g}: {', '.join(items)}")
    return "; ".join(parts)


def table(entries: list[Entry]) -> str:
    methods = reports.PAPER_METHODS
    lines = ["| model | seed | MC T/R | inputs | captures | GPU | " + " | ".join(methods) + " |",
        "| --- | --- | --- | --- | --- | --- | " + " | ".join("---" for _ in methods) + " |"]
    for e in entries:
        for s, st in e.seeds.items():
            caps = f"{sum(c['exists'] for c in st.captures)}/{len(st.captures)}" if st.captures else ""
            cells = [st.methods[a].code() if a in st.methods else "" for a in methods]
            row = [e.model, str(s), f"{e.teacher_draws}/{e.ref_draws}", "ok" if not st.missing else
                "no " + ", ".join(st.missing), caps, gpu_summary(st.gpus), *cells]
            lines.append("|" + "|".join(f" {c} " if c else " " for c in row) + "|")
    return "\n".join(lines)


def section(title: str, items: list[str]) -> None:
    print(f"\n## {title} ({len(items)})\n")
    print("\n".join(f"- {i}" for i in items) if items else "None.")


def main() -> None:
    args = cli.parser(__doc__).parse_args()
    entries = [entry(m, args.seeds) for m in args.models or adapters.ids()]
    print("# Model registry\n\nMethod cells: source f (fit file) / s (stored predictive) / n (the network), then r "
        "(paper row); - absent, E declared (EXCEPTIONS), ! a gap. A blank cell: not a method of the model.\n")
    print(table(entries))
    listed = {(e.model, s) for e in entries for s in e.seeds}
    section("Exceptions", [f"{x.model} seeds {list(x.seeds)} {'/'.join(x.methods)}: no {' / '.join(x.parts)}. {x.why} "
        f"({x.date})" for x in EXCEPTIONS if any((x.model, s) in listed for s in x.seeds)])
    section("Stale exceptions", [f"{x.model} seeds {list(x.seeds)} {'/'.join(x.methods)}: covers nothing now"
        for x in stale(entries)])
    section("Gaps", [g for e in entries for g in gaps(e)])
    section("Tolerance overrides", [f"{o.model} {o.check}: {o.tol:g}. {o.why} ({o.date})" for o in OVERRIDES
        if o.model in {e.model for e in entries}])


if __name__ == "__main__":
    main()
