"""The score step: every output of every method of one (model, seed) becomes a report row.

plan picks each output's path (complete / cpu / gpu / stored); Scoring holds the reference, its draws and their
halves' MI, and Scoring.metrics is the one function that turns a predictive into a row's metrics (heads, fidelity, the
energy distance of energy.py, rho_MI); score writes <name>_seed<N>.json and its predictions through reports.write_run,
which refuses a row without any of them. The FLOP table comes from the bench cells (load_flops) or flops.count
(flops_table). The driver cvp.pipeline.run calls score.score.
"""
import functools
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from cvp.evaluation import heads, names as NM, reports
from cvp.evaluation.heads import downstream_from
from cvp.pipeline import (
    capture,
    config,
    energy as ED,
    fitting as FIT,
    provenance as PV,
    tolerance as TOL,
    views,
)
from cvp.pipeline.adapters.base import ModelAdapter
from cvp.pipeline.config import MAX_BLOCKS, REPO, noise_of, noise_tag
from cvp.pipeline.flops import count
from cvp.pipeline.methods import base as B
from cvp.pipeline.methods.mc import MCMethod
from cvp.pipeline.methods.student import make_student
from cvp.pipeline.methods.twin import READOUT_DRAWS, READOUT_SEED, TwinMethod
from cvp.sampling import ddp
from cvp.sampling.counter_rng import STREAMS

SCORER = "cvp.pipeline.score"   # provenance.scorer of the reports written here (the one report format's tag)
ED_KEYS = ("ed_h", "ed_e")
SKIP = ("complete", "no fit", "no input", "other fit")


def required(ad: ModelAdapter, method) -> tuple:
    """The row keys of a method's output: flops_rel_full where its cost has a bench cell (Method.bench_kind)."""
    return reports.required(ad.head, views.labelled(ad)) + (("flops_rel_full",)
        if ad.bench_flops and method.bench_kind() else ())


# ── signatures and the plan ──────────────────────────────────────────────────

def stored(ad: ModelAdapter, method) -> bool:
    """A method read from the adapter's stored files (ad.stored_methods)."""
    return method.name in ad.stored_methods


def method_fit(ad: ModelAdapter, seed: int, method) -> tuple[str | None, dict | None]:
    """(None or the plan path "no fit" / "no input" / "other fit" (a file of another protocol,
    Method.other_protocol), the fit the method is scored with: its file, a stored method's {"stored": source}, None for a method without a fit)."""
    if stored(ad, method):
        if ad.stored_fit_source(seed, method.name) is not None:
            return None, ad.stored_fit(seed, method.name)
        src = ad.stored_source(seed, method.name)
        return ("no input", None) if src is None else (None, {"stored": src, "adopted_from": src})
    if not method.fitted:
        return None, None
    fit = B.load_fit(ad, seed, method.fit_name(ad, seed))
    if (why := method.other_protocol(method.adapter(ad), seed, fit)) is not None:
        print(f"  {ad.model} seed {seed} {why}: skipped", flush=True)
        return "other fit", None
    return ("no fit", None) if fit is None else (None, fit)


def row_sig(method, row: dict) -> list | None:
    """The fit signature of a stored row: the pipeline's rows carry fit_sig; today's paper rows give it by their fields."""
    if "fit_sig" in row or not method.fitted:
        return row.get("fit_sig")
    if method.name == "map_T":
        return [row.get("T")]
    if method.name == "map_VS":
        return [row.get("lbfgs_iters")]
    return [row.get("fit_lr"), row.get("fit_flags")]


def row_noise(name: str, row: dict) -> str:
    """The noise mode of a stored row's draws (config.noise_of); a point method draws nothing, so its mode is NOISE."""
    return config.NOISE if name in reports.POINT_METHODS else noise_of(row)


def has_record(name: str, preds: dict) -> bool:
    return name in preds or f"{name}_b0" in preds


def plan(ad: ModelAdapter, seed: int, methods, target: dict, preds: dict, port: dict) -> dict:
    """{method name: (path, {output: (missing keys, the stored row to compare or None)}, fit)}; a method runs predict
    (gpu / stored) when any output needs it. Each output gets one path:

        complete    the target report holds the output's row at the fit's signature with every metric: kept,
                    whatever its noise mode (a "cuda" row stays complete under "counter")
        cpu         only label / fidelity / rho_MI / FLOP keys are missing and its record is stored: computed on CPU
        gpu         the method's predict and every metric; a stored row of the same fit is compared (tolerance.compare,
                    under new_draws when its noise mode is another: tolerance.row_regime)
        stored      a method in ad.stored_methods: its saved predictive, or its saved weights where ad.stored_fit has
        them no fit / no input   a fitted method without its file, or a stored method without its predictive: skipped
    """
    out = {}
    port_rows = {n: port["methods"][k] for n, k in port.get("paper_methods", {}).items()}
    flops_known = "relative_to_map" in target.get("flops", {})
    for method in methods:
        skip, fit = method_fit(ad, seed, method)
        if skip:
            out[method.name] = (skip, {o: ([], None) for o in method.outputs}, None)
            continue
        sig, redo = method.fit_sig(fit), "stored" if "stored" in (fit or {}) else "gpu"
        need = required(ad, method)
        paths, outs = [], {}
        for o in method.outputs:
            row = target.get("methods", {}).get(o)
            if row is not None and row_sig(method, row) == sig and has_record(o, preds):
                missing = [k for k in need if k not in row]
                cpu_ok = not set(missing) & set(ED_KEYS) and (flops_known or "flops_rel" not in missing) and o in preds
                paths.append("complete" if not missing else "cpu" if cpu_ok else redo)
                outs[o] = (missing, row)
                continue
            old = row if row is not None and row_sig(method, row) == sig else port_rows.get(o)
            adopted = old is not None and old is port_rows.get(o) and fit is not None and "adopted_from" in fit
            if old is not None and row_sig(method, old) != sig and not adopted:
                old = None   # adopted: a spec fit file copied from the very fit this ported row was scored with
            paths.append(redo)
            outs[o] = (list(need), old)
        path = redo if redo in paths else "cpu" if "cpu" in paths else "complete"
        out[method.name] = (path, outs, fit)
    return out


def target_state(ad: ModelAdapter, seed: int, name: str) -> tuple[dict, dict, dict]:
    """(The target report written here before or {}, its predictions {method: {field: array}} under
    the new names,
    today's ported report_seed<N>.json (a view: its own, views.report_name) or {}); a ported target is refused."""
    target, port, the = {}, {}, views.report_name(ad, "report")
    if reports.report_path(ad.model, seed, name).exists():
        rep = reports.load(ad.model, seed, name)
        if rep.get("provenance", {}).get("scorer") != SCORER:
            raise RuntimeError(f"{reports.report_path(ad.model, seed, name)} is a ported report ({len(rep['methods'])} "
                "methods): write the pipeline's rows under another --report name")
        target = rep
    if reports.report_path(ad.model, seed, the).exists():
        rep = reports.load(ad.model, seed, None if ad.view is None else the)
        if rep.get("provenance", {}).get("scorer") != SCORER:
            port = rep
    preds = {}
    pp = reports.predictions_path(ad.model, seed, name)
    if target and pp.exists():
        with np.load(pp) as z:
            for k in z.files:
                if "/" in k:
                    a, field = k.split("/", 1)
                    preds.setdefault(NM.record(a), {})[field] = z[k]
    return target, preds, port


def repro(name: str, new: dict, old: dict | None, regime: str, n_test: int) -> float:
    if old is None:
        return float("nan")
    c = TOL.compare(old, new, regime, n_test)
    if c.bad:
        raise RuntimeError(f"{name}: the rescore does not reproduce the stored row under {regime} (stored, new): "
            f"{c.bad}")
    return c.worst


# ── metrics ──────────────────────────────────────────────────────────────────

def mi_rows(draws: np.ndarray, a: int, b: int, rows: int = 1024) -> np.ndarray:
    """MI of the draws [:, a:b] in row chunks (scoring.mi_of, row-wise)."""
    return np.concatenate([mi_of(draws[i:i + rows, a:b]) for i in range(0, len(draws), rows)])


def rho_mi(mi: np.ndarray, half_mi: list) -> float | None:
    """The mean over the two reference halves of spearman(method MI, half MI); None for a point mass."""
    if np.isnan(mi).all():
        return None
    return float(np.mean([rho(mi, h) for h in half_mi]))


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def mi_of(draws: np.ndarray) -> np.ndarray:
    """Per-image MI of a [N, m, K] block of probability draws: H(mean) - mean H."""
    p = draws.astype(np.float32)
    return entropy(p.mean(1)) - entropy(p).mean(1)


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def average_rows(rows: list[dict]) -> dict:
    """The mean of each metric VALUE over the blocks (None where a block has None)."""
    return {k: (None if any(r[k] is None for r in rows) else float(np.mean([r[k] for r in rows]))) for k in rows[0]}


def fill_default(name: str, row: dict, recs: dict) -> None:
    """A kept row without the default metric set (reports.UNCERTAINTY, DETECTION) gets it from its per-example record,
    in place; a blocked row (MC-m) from each block's record, then their mean."""
    if "entropy_mean" in row:
        return
    if not row.get("blocks"):
        row |= heads.default_set(recs[name])
        return
    for g, block in enumerate(row["blocks"]):
        block |= heads.default_set(recs[f"{name}_b{g}"])
    keys = [k for k in reports.UNCERTAINTY + reports.DETECTION if k in row["blocks"][0]]
    row |= average_rows([{k: b[k] for k in keys} for b in row["blocks"]])


# ── the report-level pieces ──────────────────────────────────────────────────

FLOP_KINDS   = {"map": "map", "map_T": "map", "map_VS": "map", "streamlining": "stream", "streamlining_k1": "stream",
    "cvp": "cvp", "cvp_k1": "cvp", "bdk": "loramerged", "ledd": "loramerged", "pend2": "loramerged"}

FLOP_GLOB = "results/bench/flops/*.json"


@functools.cache
def load_flops() -> dict:
    """The bench cells (FLOP_GLOB): cell -> GFLOPs per example (an MC cell: one draw's forward); a cell counted
    twice must agree. Read once per process."""
    out = {}
    for f in sorted(glob.glob(str(REPO / FLOP_GLOB))):
        for r in json.loads(Path(f).read_text())["rows"]:
            v = r["forward_total_gflops"] if r["cell"].endswith("_mc") else r["total_gflops"]
            if r["cell"] in out and abs(out[r["cell"]] - v) > 1e-6 * v:
                raise SystemExit(f"{r['cell']}: {out[r['cell']]} vs {v} GFLOPs in {f}")
            out[r["cell"]] = v
    return out



def flops_table(ad: ModelAdapter, seed: int, dev) -> dict:
    """The FLOPs (flops.count) of one test input over the paper methods and every rule set of the adapter
    (ad.map_sets: a twin method costs like its rules' twin at T = 1)."""
    x = torch.utils.data.default_collate([ad.test_images(seed)[0][0]]).to(dev)
    net = ad.load_map(seed, dev)
    f = {"map": count(lambda: net(x))[0]}
    for rule in ad.map_sets:
        twin = ad.make_twin(seed, dev, rule, None, READOUT_DRAWS)
        f[rule] = count(lambda t=twin: t(x))[0]
    bdk = make_student(ad, "bdk", net, FIT.Teacher(ad.teacher_path(seed), dev), dev)[0].eval()
    f["lora_unmerged"] = count(lambda: bdk(x))[0]
    head = getattr(net, ad.head_attr)
    f["ledd_head"] = 2 * head.in_features * head.out_features
    rel = {"map": 1.0, "map_T": 1.0, "map_VS": 1.0, "cvp": f["cvp"] / f["map"], "cvp_k1": f["cvp"] / f["map"],
        "streamlining": f["streamlining"] / f["map"], "streamlining_k1": f["streamlining"] / f["map"], "bdk": 1.0,
        "ledd": 1.0 + f["ledd_head"] / f["map"], "pend2": 1.0, **{r: f[r] / f["map"] for r in ad.map_sets}}
    return {"flops_per_image": f, "relative_to_map": rel, "lora_unmerged_rel": f["lora_unmerged"] / f["map"],
        "note": "flops.count: matmul / conv at 2 x MACs, every other computing op 1 per output element"}


def port_flops(port: dict, names) -> dict:
    """The spec families' FLOP table from today's ported paper rows; the hybrids (names.HYBRID) are left out: their
    cost is their plan's own FLOP count (HybridMethod.cost)."""
    names = [a for a in names if not NM.HYBRID.fullmatch(a)]
    rows = {a: port["methods"][k] for a, k in port.get("paper_methods", {}).items()}
    if "map_VS" not in rows and "map" in rows:
        rows["map_VS"] = rows["map"]
    for a in names:   # a budget method (_n<N>) costs what its stem costs; a CVP placement method or logit map what the
        # paper CVP twin costs (the scales add one multiply per site), a Streamlining logit map what Streamlining costs
        stem = re.sub(r"_n\d+$", "", a)
        src = stem if stem in rows else next((b for b in ("cvp", "streamlining") if stem.startswith(f"{b}_") and b in
            rows), None)
        if a not in rows and src is not None:
            rows[a] = rows[src]
    missing = [a for a in names if "flops_rel" not in rows.get(a, {})]
    if missing:
        raise RuntimeError(f"no ported flops_rel for {missing}: no FLOP table for this spec model")
    return {"relative_to_map": {a: rows[a]["flops_rel"] for a in names},
        "note": "flops_rel of the ported report's paper rows (cvp.pipeline.score.port_flops)"}


def complete_curve(curve: dict, z, half: list, draws: np.ndarray, head: str = "softmax", labelled: bool = True) -> list:
    """The MC-m curve's missing label metrics (none unlabelled) from the reference's block
    scalars, its rho_MI from the stored draws, in place; the keys still missing."""
    keys = heads.label_metrics(head) if labelled else ()
    for m, row in curve.items():
        for g, block in enumerate(row.get("blocks", [])):
            if all(k in block for k in keys) or f"conf_m{m}g{g}" not in z.files:
                continue
            c, s = (torch.as_tensor(z[f"{a}_m{m}g{g}"]) for a in ("conf", "score"))
            block |= {"nll": float(z[f"loss_m{m}g{g}"].mean()), "acc": s.mean().item(),
                **downstream_from(s, c, torch.as_tensor(z[f"brier_m{m}g{g}"]))} | {k: block[k] for k in block}
        for k in keys:
            if k not in row and row.get("blocks") and all(k in b for b in row["blocks"]):
                row[k] = float(np.mean([b[k] for b in row["blocks"]]))
        h = draws.shape[1] // 2
        if "mi_spearman" not in row and 2 <= int(m) <= h and head != "sigmoid":
            n = int(m)
            row["mi_spearman"] = float(np.mean([rho(mi_rows(draws, i * h + g * n, i * h + (g + 1) * n), half[1 - i])
                for i in (0, 1) for g in range(min(MAX_BLOCKS, h // n))]))
    return sorted({k for row in curve.values() for k in keys if k not in row})


def test_labels(ad: ModelAdapter, z) -> torch.Tensor | None:
    """The reference's labels; None on an unlabelled view (its placeholder labels are never read)."""
    if not views.labelled(ad):
        return None
    if ad.head == "sigmoid":
        return heads.dense_labels(z["labels"], z["label_scores"], ad.n_classes)
    return torch.as_tensor(z["labels"])


def mc_reference(ad: ModelAdapter, z, prev: dict) -> dict:
    if not views.labelled(ad):
        return {}
    if all(k in prev for k in heads.label_metrics(ad.head)):
        return prev
    return B.clean(heads.reference_row(ad.head, torch.as_tensor(z["mean_probs"]), test_labels(ad, z))) | prev


def mc_cost(ad: ModelAdapter, seed: int, rows: dict) -> dict:
    """The cost block: the MC-m rows' forward passes beside MAP + T (one pass) and CVP (one pass, its op count from
    THE report's paper row)."""
    rep = reports.load(ad.model, seed)
    cvp, map_T = reports.paper_row(rep, "cvp"), reports.paper_row(rep, "map_T")
    return {"forward_passes_per_input": {**{k: r["forward_passes"] for k, r in rows.items() if "forward_passes" in r},
        "map_T": 1, "cvp": 1}, "cvp_flops_rel": cvp.get("flops_rel"), "cvp_flops_rel_full": cvp.get("flops_rel_full"),
        "map_T_flops_rel": map_T.get("flops_rel"),
        "note": "MC-m: m full forward passes per test input (flops_rel = m, the MC curve's convention); MAP + T: one "
            "MAP pass; CVP: one moment-propagating pass, flops_rel / flops_rel_full its op count over MAP's "
            "(report_seed<N>.json paper row)"}


# ── one output's row ─────────────────────────────────────────────────────────

class Scoring:
    """What every row of one (model, seed) is scored against: the reference, its record, the reference draws and their
    halves' MI, the sigmoid head's top answers; metrics() builds every row's metrics. n: only the first n test rows
    (a smoke run of a study; None: all)."""

    def __init__(self, ad: ModelAdapter, seed: int, dev, z, n: int | None = None):
        self.ad, self.seed, self.dev, self.z = ad, seed, dev, z
        rows = slice(n)
        y = test_labels(ad, z)
        self.ref = heads.reference(ad.head, torch.as_tensor(z["mean_probs"][rows], device=dev),
            torch.as_tensor(z["mean_sample_entropy"][rows], device=dev), None if y is None else y[rows].to(dev))
        self.ref_rec = heads.per_example(ad.head, self.ref["mean"], self.ref["MI"], self.ref)
        with np.load(ad.draws_path(seed)) as dz:
            self.draws_np = dz["draws"][rows]
            stored_half = dz["half_mi"][:, rows] if "half_mi" in dz.files else None
            self.top = torch.as_tensor(dz["top_answers"][rows]).long() if ad.head == "sigmoid" else None
        if len(self.draws_np) != len(self.ref["mean"]):
            raise RuntimeError(f"{len(self.draws_np)} draw rows, {len(self.ref['mean'])} reference rows")
        self.h = self.draws_np.shape[1] // 2
        if ad.head == "sigmoid" and stored_half is None:
            raise RuntimeError("the sigmoid head's draws file holds no half_mi")
        self.half_mi = list(stored_half) if ad.head == "sigmoid" else [mi_rows(self.draws_np, 0, self.h),
            mi_rows(self.draws_np, self.h, 2 * self.h)]
        self.draws, self.w = None, None

    def _draws(self) -> None:
        if self.draws is None:
            self.draws = torch.from_numpy(self.draws_np)
            self.w = None if self.ad.head == "sigmoid" else ED.teacher_within(self.draws, self.dev)

    def ed(self, spec: dict | None) -> dict | None:
        """{geom: per-row ED [N]} of a spec (energy.method_ed / sigmoid_ed), or its precomputed "ed"."""
        if spec is None:
            return None
        if "ed" in spec:
            return spec["ed"]
        self._draws()
        if self.ad.head == "sigmoid":
            return ED.sigmoid_ed(spec, self.draws, self.top, self.dev, config.NOISE)
        return ED.method_ed(spec, self.draws, self.w, self.dev, config.NOISE)

    @torch.no_grad()
    def ed_points(self, probs: torch.Tensor, row0: int) -> dict:
        """{geom: per-row ED [B] (CPU)} of the S equally weighted atoms probs [B, S, K] (on the device) of test rows
        row0..: method_ed's "points" (W_q the V-statistic), the sigmoid head on the reference's top answers in the
        Bernoulli embedding (sigmoid_ed's)."""
        self._draws()
        out = {g: [] for g in ED.GEOMS}
        for i in range(0, len(probs), ED.CHUNK):
            q = probs[i:i + ED.CHUNK].float()
            r = slice(row0 + i, row0 + i + len(q))
            tt = self.draws[r].to(self.dev).float()
            if self.ad.head == "sigmoid":
                ki = self.top[r].to(self.dev)
                q = heads.bernoulli_embedding(q.gather(-1, ki[:, None].expand(-1, q.shape[1], -1)))
                tt = heads.bernoulli_embedding(tt)
                w = {g: ED.pair_mean(f(tt), None) for g, f in ED.GEOMS.items()}
            else:
                w = {g: self.w[g][r] for g in ED.GEOMS}
            for g in ED.GEOMS:
                out[g].append(ED.rel_ed(q, tt, w[g], g, "v").cpu())
        return {g: torch.cat(v) for g, v in out.items()}

    def metrics(self, q: torch.Tensor | None = None, mi: torch.Tensor | None = None, spec: dict | None = None, *,
            rec: dict | None = None, ed: dict | None = None) -> tuple[dict, dict]:
        """(metrics, per-example record) of one predictive: every key of reports.FIDELITY, the head's label metrics
        (labelled) and the default metric set. The predictive comes in one of three forms:

            predictive  q [N, K] and its MI [N] (None: a point mass), with spec its distribution for the energy
                        distance ({"kind": "gauss" / "point" / "dirich" / "draws" / "points", ...}; None: none
                        stored; "points": the S equally weighted atoms of a discrete predictive, their per-row
                        ED "ed" {geom: [N]} reduced per test batch (ed_points) and their count "s")
            draws       q and mi None, spec {"kind": "draws", "probs": [N, S, K]}: q their mean, MI H(q) - mean H
                        (None for one draw)
            record      rec, a per-example record (heads.per_example), and ed its per-example energy distance
                        {geom: [N]} (None: not known)

        A metric the form cannot have is None by rule here: the MI keys and mi_spearman of a point mass, the energy
        distance without a distribution. Raises when a required metric is missing."""
        ad = self.ad
        if rec is None:
            if q is None:
                p = spec["probs"].float()
                q = p.mean(1)
                mi = None if p.shape[1] == 1 else heads.entropy(ad.head, q) - heads.entropy(ad.head, p).mean(1)
            rec, ed = heads.per_example(ad.head, q, mi, self.ref), self.ed(spec)
            row = heads.compare(ad.head, q, mi, self.ref)
        else:
            row = heads.from_record(ad.head, rec, self.ref_rec)
        row = B.clean(row | {"mi_spearman": rho_mi(rec["mi"], self.half_mi)} | {f"ed_{g}": None if ed is None else
            ed[g].mean().item() for g in ED.GEOMS})
        missing = [k for k in reports.required(ad.head, views.labelled(ad), new=True) if k != "flops_rel"
            and k not in row]
        if missing:
            raise KeyError(f"{ad.model}: a row without {missing}")
        return row, rec

    def provenance(self, method, fit: dict | None) -> dict:
        """A row's provenance record: the reference, its draws, the network and the fit file it was scored with (a
        stored method's source is the row's stored_source / stored_state)."""
        ad, seed = self.ad, self.seed
        inputs = {"test_ref": ad.testref_path(seed), "draws": ad.draws_path(seed), **PV.checkpoint(ad, seed)}
        if fit is not None and not {"stored", "stored_state"} & set(fit):
            inputs["fit"] = B.fit_path(ad, seed, method.fit_name(ad, seed))
        return PV.record("run.score", {"seed": seed, "eval": READOUT_SEED, "ed": ED.ENERGY_SUBSET_SEED},
            {k: STREAMS[k] for k in ("predictive", "ed_gauss", "ed_dirichlet", "student")}, inputs,
            {"reference": int(self.draws_np.shape[1]),
                **({"readout": READOUT_DRAWS} if isinstance(method, TwinMethod) else {})},
            {"score_batch": ad.score_batch, "draw_chunk": ad.draw_chunk, "mc_batch": ad.mc_batch}
            | ({"processes": ddp.world_size()} if ddp.world_size() > 1 else {}))

    def row(self, ad, method, name: str, o: B.Output, fit: dict | None, cost: dict, stored: bool) -> tuple[dict, dict]:
        """(row, {record key: per-example record}) of one non-blocked output."""
        if len(o.q) != len(self.ref["mean"]):
            raise RuntimeError(f"{name}: {len(o.q)} rows against the reference's {len(self.ref['mean'])}")
        spec = o.spec
        row, rec = self.metrics(o.q, o.mi, spec)
        n_ed = None if spec is None else spec["s"] if spec["kind"] == "points" else spec["probs"].shape[1] if \
            spec["kind"] == "draws" else {"gauss": ED.ENERGY_FULL_S, "point": 1, "dirich": ED.DIR_DRAWS}[spec["kind"]]
        row |= {"ed_kind": None if spec is None else spec["kind"], "ed_draws": n_ed,
            "ed_ref_draws": int(self.draws_np.shape[1]),
            "flops_rel": cost["flops_rel"], "fit_sig": method.fit_sig(fit),
            "fit_file": ad.fit_path(self.seed, method.fit_name(ad, self.seed)).name if fit is not None and not stored else None,
            **noise_tag()}
        if ad.head == "sigmoid":
            row["ed_features"] = f"Bernoulli embedding of the reference's top-{self.top.shape[1]} answers"
        if stored:
            row["stored_source"] = fit["stored"]
        if self.dev.type == "cuda":
            row["gpu"] = torch.cuda.get_device_name(self.dev)
        if fit is not None and "gpu" in fit:
            row["fit_gpu"] = fit["gpu"]
        if row["ed_h"] is None:
            row["holes"] = {"keys": list(ED_KEYS), "why": f"{fit['stored']} stores no distribution parameters (the "
                "VQA L-EDD students saved probs_det and logit_var, no logit mean): the energy distance stays open "
                "until the student is refit"}
        if spec is not None and spec["kind"] == "dirich":   # its predictive softmax(z) as a point mass too
            pe = self.ed({"kind": "point", "probs": spec["probs"]})
            row |= {"ed_h_pred": pe["h"].mean().item(), "ed_e_pred": pe["e"].mean().item()}
        if "flops_rel_full" in cost:
            row["flops_rel_full"] = cost["flops_rel_full"]
        if o.mi is None and name not in reports.POINT_METHODS:   # reports.is_point: a point mass outside POINT_METHODS
            row["point"] = True
        return row | o.extra | {"provenance": self.provenance(method, fit)}, {name: rec}

    def blocked_row(self, ad, method, name: str, o: B.Output, fit: dict | None, cost: dict) -> tuple[dict, dict]:
        """(row, records) of a blocked output: the MC-m rows (heads.from_record per block, the mean of its draws' ED)."""
        rows, recs = [], {}
        for g, b in enumerate(o.blocks):
            recs[f"{name}_b{g}"] = b["record"]
            rows.append(self.metrics(rec=b["record"], ed=b["ed"])[0])
        extra = dict(o.extra)
        m = extra.pop("check_curve_m", None)
        row = average_rows(rows) | {"blocks_m": len(rows), "blocks": rows} | extra | cost | {
            "fit_sig": method.fit_sig(fit), "provenance": self.provenance(method, fit)}
        if m is not None:   # max |per-example KL of block g - the test reference's kl_m<m>g<g>| over the stored blocks
            d = [float(np.abs(recs[f"{name}_b{g}"]["kl"] - self.z[f"kl_m{m}g{g}"]).max())
                for g in range(len(rows)) if f"kl_m{m}g{g}" in self.z.files]
            row["check_curve_kl"] = max(d) if d else None
        return row, recs


# ── score ────────────────────────────────────────────────────────────────────

def flop_table(ad: ModelAdapter, seed: int, dev, target: dict, port: dict, methods, names: list) -> dict:
    """The report's FLOP table: the target's own when it holds every twin method's rule set, else the ported paper rows'
    (ad.ported_flops; a view of such a model: the model's own report's rows), else measured (flops_table)."""
    stored = target.get("flops", {}).get("relative_to_map")
    if stored is not None and {a.cost_key for a in methods if isinstance(a, TwinMethod)} <= set(stored):
        return target["flops"]
    if ad.ported_flops:
        return port_flops(port if ad.view is None else reports.load(ad.model, seed), names)
    return flops_table(ad, seed, dev)


def score(ad: ModelAdapter, seed: int, dev, methods, name: str, dry: bool, regime: str | None = None) -> None:
    """Score every output of every method into <name>_seed<N>.json and <name>_predictions_seed<N>.npz (plan's paths).
    Under --gpus N every process runs this; the loops over test rows split their batches across the processes and
    join the rows (cvp.sampling.ddp), and rank 0 writes.

    A blocked output (MC-m) is the mean of its blocks' rows, with records "<output>_b<g>/<field>". The report level
    adds mc_reference, the MC-m curve (completed from the reference's block scalars), the MC-vs-MC energy distance
    and the FLOP table. provenance.scorer stays "cvp.pipeline.score": target_state reads it. A method fitted on test
    half A scores only into a report of the view of half B (reports.half_b_only).
    """
    t0 = time.time()
    reports.half_b_only(ad.model, seed, [a.name for a in methods], name)
    target, preds, port = target_state(ad, seed, name)
    todo = plan(ad, seed, methods, target, preds, port)
    tag = f"{ad.model} seed {seed} -> {reports.report_path(ad.model, seed, name).name}"
    for a, (path, outs, _) in todo.items():
        for o, (missing, old) in outs.items():
            extra = "" if path not in ("gpu", "stored") else \
                f" (compare with {'a stored row' if old is not None else 'no stored row'})"
            print(f"  {tag} {o:16s} {path:8s} {missing if path == 'cpu' else ''}{extra}", flush=True)
    if dry:
        curve_ok = ad.curve_path(seed).exists()
        shown = "none (the view draws no curve)" if not capture.curve_plan(ad)[1] else \
            "from " + ad.curve_path(seed).name if curve_ok else "MISSING"
        print(f"  {tag}: report level: flops table {'stored' if 'flops' in target else 'computed (GPU)'}, "
            f"ed_floor {'stored' if (target or port).get('ed_floor') else 'computed'}, "
            f"mc_curve {shown}", flush=True)
        return
    if all(p in SKIP for p, *_ in todo.values()) and target:
        print(f"  {tag}: every method complete, skipping", flush=True)
        return
    z = np.load(ad.testref_path(seed))
    sc = Scoring(ad, seed, dev, z)
    names = [o for a in methods for o in a.outputs if not isinstance(a, MCMethod)]
    flops = flop_table(ad, seed, dev, target, port, methods, names)
    ctx = B.Context(ad, seed, dev, torch.as_tensor(z["map_probs"]), z["question_id"], z["labels"])
    ctx.flops, ctx.ref, ctx.draws_np, ctx.ed_points = flops, sc.ref, sc.draws_np, sc.ed_points
    ctx.todo = {a for a, (path, *_) in todo.items() if path == "gpu"}
    rows = dict(target.get("methods", {}))
    recs = {k: v for k, v in preds.items() if re.sub(r"_b\d+$", "", k) in rows}
    by_name = {a.name: a for a in methods}
    for k, (a, (path, outs, fit)) in enumerate(todo.items()):
        method = by_name[a]
        if path in SKIP:
            continue
        cost = method.cost(ad, seed, ctx)
        if path == "cpu":
            for o, (missing, old) in outs.items():
                if not missing:
                    continue
                new = sc.metrics(rec=preds[o])[0] | cost
                rows[o] = old | {k2: new[k2] for k2 in missing}
                print(f"  [{k + 1}/{len(todo)}] {o}: {missing} from its record (CPU)", flush=True)
            continue
        stored = path == "stored"
        got = {method.name: B.stored_output(method.name, ctx)} if stored else method.predict(ad, seed, fit, ctx)
        for o, out in got.items():
            if out.blocks is None:
                row, rec = sc.row(ad, method, o, out, fit, cost, stored)
            else:
                row, rec = sc.blocked_row(ad, method, o, out, fit, cost)
            old = outs[o][1]
            worst = repro(o, row, old, regime or TOL.row_regime(None if old is None else old.get("gpu"),
                TOL.device_gpu(dev), row_noise(o, old or {})), len(z["labels"]))
            rows[o] = row
            recs |= rec
            rho = "-" if row["mi_spearman"] is None else f"{row['mi_spearman']:.4f}"
            loss, acc = heads.label_metrics(ad.head)[:2]
            labels = f"  {loss} {row[loss]:.4f}  {acc} {100 * row[acc]:.2f}" if views.labelled(ad) else ""
            ed_h = "hole" if row["ed_h"] is None else f"{row['ed_h']:.4f}"
            diff = "" if old is None else f"max rel diff to the stored row {worst:.2e}  "
            print(f"  [{k + 1}/{len(todo)}] {o:16s} KL {row['kl_to_mc']:.5f}{labels}  ED_h {ed_h}  rho_MI {rho}  "
                f"{diff}[{time.time() - t0:.0f}s]", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    with open(ad.curve_path(seed)) as fh:
        cj = NM.curve(json.load(fh))
    curve = target.get("mc_curve") or {str(m): v | {"flops_rel": float(m)} for m, v in cj[ad.curve_key()].items()}
    still = complete_curve(curve, z, sc.half_mi, sc.draws_np, ad.head, views.labelled(ad))
    if still:
        print(f"  {tag}: MC curve rows still without {still} (no per-example block scalars)", flush=True)
    halves = target.get("ed_floor") or port.get("ed_floor")
    if not halves:
        d = torch.from_numpy(sc.draws_np)
        halves = ED.halves_curve(heads.bernoulli_embedding(d) if ad.head == "sigmoid" else d, dev)
    if not rows:
        print(f"  {tag}: no method scored (no fit files), nothing written", flush=True)
        return
    for o, row in rows.items():
        fill_default(o, row, recs)
    if not ddp.is_main():   # every process computed every row; rank 0 writes them
        return
    labels = z["labels"]
    reports.write_predictions(ad.model, seed, ad.test_ids(seed), labels, recs | {"reference": sc.ref_rec}, name,
        label_scores=z["label_scores"] if ad.head == "sigmoid" else None)
    report = {"head": ad.head, **({} if views.labelled(ad) else {"labelled": False}), "ref_draws": ad.ref_draws,
        "n_test": len(labels), "methods": rows,
        "paper_methods": {a: a for a in rows if a in reports.PAPER_METHODS}, "mc_reference": mc_reference(ad, z,
        target.get("mc_reference") or cj["mc_reference"]), "mc_curve": curve, "ed_floor": halves,
        "flops": flops, "mi_spearman_floor": f"the two MC-{sc.h} halves of {ad.draws_path(seed).name} (mean over "
        "halves)", "provenance": {"scorer": SCORER, "test_ref": ad.testref_path(seed).name,
        "curve": f"{ad.curve_path(seed).name}:{ad.curve_key()}", "draws": ad.draws_path(seed).name, **noise_tag()}
        | PV.record("run.score", {"seed": seed}, None, {"test_ref": ad.testref_path(seed), "draws": ad.draws_path(seed),
        "curve": ad.curve_path(seed), **PV.checkpoint(ad, seed)}, {"reference": ad.ref_draws}, {"report": name})}
    if any("forward_passes" in r for r in rows.values()):
        report["cost"] = mc_cost(ad, seed, rows)
    holes = {a: r["holes"] for a, r in rows.items() if r.get("holes")}
    if holes:   # a row's declared holes (stored methods' missing inputs): the only None write_run lets through
        report["holes"] = holes
        print(f"  {tag}: HOLES (no stored distribution): {holes}", flush=True)
    path = reports.write_run(ad.model, seed, report, name)
    print(f"  -> {path} ({len(rows)} rows) [{time.time() - t0:.0f}s]", flush=True)
