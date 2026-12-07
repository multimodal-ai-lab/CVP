"""Per-example predictions of report methods on chosen test inputs, cached in one npz per (model, seed).

predict_examples(model, seed, ids, methods) returns, per method name, a dict of arrays in the order of `ids` (the
dataset's own test ids, ModelAdapter.test_ids): "probs" [n, K] the predictive, plus "mu" / "var" [n, K] the logit
Gaussian of a twin method. A method runs through its Method class with its stored fit file; a twin's sampled readout
draws each input's noise by its test row, so a row does not depend on the other ids of the call. mc<m> returns
"draws" [n, m, C], the per-draw probabilities: the first m draws of the stored reference draws (draws_path; under the
sigmoid head their C top answers, "answers" [n, C]), and draws on the GPU only what the file lacks (EXAMPLE_STREAM,
seeded per test row).

The cache examples_seed<N>.npz in the model's report dir holds every method's rows ("<method>/ids", "<method>/<field>")
and an index: per method the stamp of its inputs (the test reference, the fit file or the draws file: sizes and
mtimes) and the source of its rows. A changed input drops that method's rows; store() writes rows computed elsewhere.

    from cvp.pipeline.examples import predict_examples
    out = predict_examples("eyepacs_vitb16_ivon", 0, [17, 42], ["mc256", "cvp", "map_T"])   # a miss runs on the GPU
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from cvp.evaluation import heads, reports
from cvp.pipeline import adapters, capture, cli, methods as M, provenance as PV
from cvp.pipeline.config import EXAMPLE_STREAM, REPO, batch_seed
from cvp.pipeline.methods.base import fit_path, load_fit, map_logits
from cvp.pipeline.methods.point import check_map
from cvp.pipeline.methods.twin import TwinMethod, moments, predictive

MC = re.compile(r"mc(\d+)")


def cache_path(model: str, seed: int) -> Path:
    return REPO / reports.REPORT_DIRS[model] / f"examples_seed{seed}.npz"


def inputs(ad, seed: int, name: str) -> list[Path]:
    """The files a method's rows depend on: the test reference, and the draws file (mc<m>) or the fit file."""
    if MC.fullmatch(name):
        return [ad.testref_path(seed), ad.draws_path(seed)]
    method = M.method(name)
    return [ad.testref_path(seed)] + ([fit_path(ad, seed, method.fit_name(ad, seed))] if method.fitted else [])


def stamp(paths) -> str:
    """One 'path size mtime_ns' line per file (path repo-relative), 'path missing' for an absent one."""
    return "\n".join(f"{PV.rel(p)} {p.stat().st_size} {p.stat().st_mtime_ns}" if p.exists() else f"{PV.rel(p)} missing"
        for p in sorted(paths))


def _load(path: Path) -> tuple[dict, dict]:
    if not path.exists():
        return {}, {}
    with np.load(path) as z:
        return json.loads(str(z["__index__"])), {k: z[k] for k in z.files if k != "__index__"}


def _put(index: dict, arrays: dict, name: str, key: str, ids: np.ndarray, fields: dict, source: str) -> None:
    """Rows `ids` of a method into the cache (replacing those ids); a stale key drops the method's rows first."""
    if index.get(name, {}).get("stamp") != key:
        for k in [k for k in arrays if k.startswith(f"{name}/")]:
            del arrays[k]
        index[name] = {"stamp": key, "sources": {}}
    old = arrays.get(f"{name}/ids", np.zeros(0, np.int64))
    if old.size and set(fields) != {k.split("/", 1)[1] for k in arrays if k.startswith(f"{name}/")} - {"ids"}:
        raise ValueError(f"{name}: new rows hold fields {sorted(fields)}, the cached rows others")
    keep = ~np.isin(old, ids)
    arrays[f"{name}/ids"] = np.concatenate([old[keep], ids])
    for f, v in fields.items():
        arrays[f"{name}/{f}"] = v if not old.size else np.concatenate([arrays[f"{name}/{f}"][keep], v])
    new = set(ids.tolist())
    src = {s: kept for s, v in index[name]["sources"].items() if (kept := [i for i in v if i not in new])}
    index[name]["sources"] = src | {source: sorted(src.get(source, []) + ids.tolist())}


def _save(path: Path, index: dict, arrays: dict) -> None:
    cli.save_npz(path, __index__=np.array(json.dumps(index)), **arrays)


def predict_examples(model: str, seed: int, ids, methods, dev=None, cache: Path | None = None) -> dict:
    """{method: {field: array over ids}} (module docstring) from the cache, computing only the missing ids on dev
    (None: the GPU in exact fp32, cli.require_exact_fp32). cache: another npz than the model's examples file."""
    ad = adapters.get(model)
    path = cache_path(model, seed) if cache is None else Path(cache)
    index, arrays = _load(path)
    ids = np.asarray(ids, dtype=np.int64)
    out, changed = {}, False
    for name in methods:
        key = stamp(inputs(ad, seed, name))
        have = arrays.get(f"{name}/ids", np.zeros(0, np.int64)) if index.get(name, {}).get("stamp") == key else []
        todo = np.setdiff1d(ids, have)
        if len(todo):
            dev = cli.require_exact_fp32() if dev is None else dev
            _put(index, arrays, name, key, todo, compute(ad, seed, name, todo, dev), "predict_examples")
            changed = True
        pos = {int(i): k for k, i in enumerate(arrays[f"{name}/ids"])}
        rows = [pos[int(i)] for i in ids]
        out[name] = {k.split("/", 1)[1]: v[rows] for k, v in arrays.items() if k.startswith(f"{name}/")}
    if changed:
        _save(path, index, arrays)
    return out


def store(model: str, seed: int, name: str, ids, fields: dict, source: str, cache: Path | None = None) -> None:
    """Rows of a method computed elsewhere (fields: arrays over ids, as predict_examples returns them) into the cache,
    stamped with the method's current inputs; source names where they come from."""
    ad = adapters.get(model)
    path = cache_path(model, seed) if cache is None else Path(cache)
    index, arrays = _load(path)
    _put(index, arrays, name, stamp(inputs(ad, seed, name)), np.asarray(ids, dtype=np.int64), fields, source)
    _save(path, index, arrays)


def rows_of(ad, seed: int, ids: np.ndarray) -> np.ndarray:
    """The test rows of the dataset ids; raises for an id the test set lacks."""
    pos = {int(i): r for r, i in enumerate(ad.test_ids(seed))}
    missing = [int(i) for i in ids if int(i) not in pos]
    if missing:
        raise KeyError(f"{ad.model} seed {seed}: no test ids {missing[:5]}")
    return np.array([pos[int(i)] for i in ids], dtype=np.int64)


def readout(ad, rows: np.ndarray, mu: torch.Tensor, var: torch.Tensor, dev) -> torch.Tensor:
    """The twin predictive of the logit Gaussians (mu, var) of test rows `rows`, each row's readout noise by its row
    (predictive's row0), under the rules the adapter is configured with."""
    return torch.cat([predictive(mu[k:k + 1], var[k:k + 1], ad.readout_kind(), 1, dev, ad.head, ad.draw_chunk,
        ad.probit, row0=int(r))[0] for k, r in enumerate(rows)])


class ExampleContext:
    """What a Method's predict reads, over the test rows `rows` only: the loader, row0, the stored MAP predictive and
    the MAP test logits."""

    def __init__(self, ad, seed: int, dev, rows: np.ndarray):
        self.ad, self.seed, self.dev, self.rows, self.row0 = ad, seed, dev, rows, 0
        self.loader = ad.loader(Subset(ad.test_set(seed), rows.tolist()), ad.score_batch)
        with np.load(ad.testref_path(seed)) as z:
            self.p_map = torch.as_tensor(z["map_probs"][rows])

    def z_test(self) -> torch.Tensor:
        net = self.ad.load_map(self.seed, self.dev)
        return map_logits(self.ad, net, Subset(self.ad.test_images(self.seed), self.rows.tolist()), self.dev).double()


def compute(ad, seed: int, name: str, ids: np.ndarray, dev) -> dict:
    rows = rows_of(ad, seed, ids)
    if mc := MC.fullmatch(name):
        return mc_draws(ad, seed, int(mc[1]), rows, dev)
    method = M.method(name)
    fit = load_fit(ad, seed, method.fit_name(ad, seed))
    if method.fitted and fit is None:
        raise FileNotFoundError(f"{ad.model} seed {seed} {name}: no fit file "
            f"{fit_path(ad, seed, method.fit_name(ad, seed)).name}")
    if isinstance(method, TwinMethod):
        twin = method.fitted_twin(ad, seed, dev, fit).eval()
        mu, var = moments(twin, ExampleContext(ad, seed, dev, rows).loader, dev)
        return {"probs": readout(ad, rows, mu, var, dev).numpy(), "mu": mu.numpy(), "var": var.numpy()}
    o = method.predict(ad, seed, fit, ExampleContext(ad, seed, dev, rows))[name]
    return {"probs": o.q.float().numpy()}


@torch.no_grad()
def mc_draws(ad, seed: int, m: int, rows: np.ndarray, dev) -> dict:
    """{"draws" [n, m, C] float16 (+ "answers" [n, C])}: the stored reference draws' first m, then the draws they lack,
    each row seeded batch_seed(EXAMPLE_STREAM, row) on its own."""
    path, have, answers = ad.draws_path(seed), np.zeros((len(rows), 0, 0), np.float16), None
    if path.exists():
        with np.load(path) as d:
            if not np.array_equal(d["question_id"], ad.test_ids(seed)):
                raise RuntimeError(f"{path.name}: its ids are not the test set's")
            have = d["draws"][rows][:, :m]
            answers = d["top_answers"][rows] if "top_answers" in d.files else None
    n = m - have.shape[1]
    if n == 0:
        return {"draws": have} | ({} if answers is None else {"answers": answers})
    net, post = ad.load(seed, dev)
    sampler = ad.sampler(post, dev)
    check_map(ad, net, seed, dev)
    new = []
    for k, (x, _, r) in enumerate(ad.loader(Subset(ad.test_set(seed), rows.tolist()), 1)):
        capture.seed_draws(sampler, batch_seed(EXAMPLE_STREAM, int(r)))
        ps = []
        for _ in range(n):
            with sampler.draw():
                p = heads.probs(ad.head, net(x.to(dev)))
            ps.append(p if answers is None else p.gather(1, torch.as_tensor(answers[k:k + 1], device=dev)))
        new.append(torch.stack(ps, 1).half().cpu().numpy())
    new = np.concatenate(new)
    out = new if not have.shape[1] else np.concatenate([have, new], 1)
    return {"draws": out} | ({} if answers is None else {"answers": answers})
