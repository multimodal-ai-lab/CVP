"""CPU checks of the model inventory (cvp.pipeline.inventory): every adapter has an entry, every declared
exception names a real model, seed and method, and one stat-only pass over the real tree completes."""
import re
import time

import pytest
import torch

from cvp.pipeline import adapters, capture, inventory, methods as M
from cvp.pipeline.adapters.base import FITTED_METHODS


def test_exceptions_name_real_methods_and_seeds():
    for x in inventory.EXCEPTIONS:
        ad, at = adapters.get(x.model), f"{x.model}:{'/'.join(x.methods)}"
        assert x.seeds and set(x.seeds) <= set(ad.seeds), f"{at}: seeds {x.seeds} vs the adapter's {ad.seeds}"
        assert x.methods and set(x.methods) <= set(ad.methods), \
            f"{at}: methods {x.methods} vs the adapter's {ad.methods}"
        assert x.parts and set(x.parts) <= {"source", "row"}, at
        assert x.why and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x.date), at


def test_method_needs_are_inventory_inputs():
    """The preflight's roles (each Method's needs) are inputs the inventory lists, for every fitted paper method."""
    ad = adapters.get("cifar10_resnet20_ivon")
    methods = M.resolve(["paper"], ad)
    assert set(FITTED_METHODS) <= {a.name for a in methods}
    assert {r for a in methods for r in a.needs} <= set(inventory.INPUTS)


def test_capture_preflight_names_a_model_without_capture_step(monkeypatch):
    ad = adapters.get("imagenet_resnet50_ivon")
    monkeypatch.setattr(ad, "capture_steps", ())   # every model has one today
    assert capture.missing_inputs(ad, 0) == ["no capture step (see its adapter)"]


@pytest.mark.slow
def test_real_tree_pass(monkeypatch):
    """Every adapter's entry over the real tree, stat-only: torch.load is never called (a fit file's gpu comes from its
    pickle header)."""
    def no_load(*a, **k):
        raise AssertionError("torch.load in the inventory")

    monkeypatch.setattr(torch, "load", no_load)
    for m in adapters.ids():
        adapters.get(m)   # the adapters' build (imports) is not the inventory's cost
    t0 = time.time()
    entries = [inventory.entry(m) for m in adapters.ids()]
    took = time.time() - t0
    for e in entries:
        ad = adapters.get(e.model)
        assert tuple(e.seeds) == tuple(ad.seeds)
        for st in e.seeds.values():
            assert set(st.methods) == set(ad.methods)
            assert all(c.code() for c in st.methods.values())
    assert inventory.table(entries).count("\n") == 1 + sum(len(e.seeds) for e in entries)
    assert took < 60, f"{took:.0f} s"


def test_fit_gpu_reads_a_fit_that_pickles_the_torch_version(tmp_path):
    """A fit dict holds torch.__version__ (a TorchVersion, rebuilt by NEWOBJ) next to tensors and its GPU name."""
    f = tmp_path / "fit.pt"
    torch.save({"gpu": "Some GPU", "torch": torch.__version__, "scales": torch.ones(3)}, f)
    assert inventory.fit_gpu(f) == "Some GPU"
