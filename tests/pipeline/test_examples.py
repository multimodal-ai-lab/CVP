"""predict_examples on the CPU fake adapter: its rows, the cache, the reference draws and store()."""
import os

import numpy as np
import pytest
import torch
from fake import CPU, fake_model

from cvp.pipeline import adapters, examples as EX
from cvp.pipeline.methods import twin as TW


@pytest.fixture
def fake(tmp_path, monkeypatch, keep_config):
    ad = fake_model(tmp_path / "m", "softmax", monkeypatch, "fake_examples")
    monkeypatch.setattr(adapters, "get", lambda model: ad)
    return ad


def test_rows_cache_and_draws(fake):
    ad = fake
    a = EX.predict_examples(ad.model, 0, [3, 1], ["map", "cvp_k1", "mc32", "mc40"], CPU)
    with np.load(ad.testref_path(0)) as z:
        assert np.array_equal(a["map"]["probs"], z["map_probs"][[3, 1]])
    with np.load(ad.draws_path(0)) as d:
        assert np.array_equal(a["mc32"]["draws"], d["draws"][[3, 1]])
        assert np.array_equal(a["mc40"]["draws"][:, :32], d["draws"][[3, 1]])
    assert a["mc40"]["draws"].shape == (2, 40, ad.n_classes)
    # the twin's readout: each row's noise by its test row, as the report's predictive over the whole test set
    twin = TW.TwinMethod("cvp_k1", "cvp", None).fitted_twin(ad, 0, CPU, None).eval()
    mu, var = TW.moments(twin, ad.loader(ad.test_set(0), 7), CPU)
    q, _ = TW.predictive(mu, var, ad.readout_kind(), 8, CPU, ad.head, ad.draw_chunk, ad.probit)
    torch.testing.assert_close(torch.as_tensor(a["cvp_k1"]["probs"]), q[[3, 1]])
    b = EX.predict_examples(ad.model, 0, [1, 5], ["cvp_k1", "mc40"], CPU)
    for m in ("cvp_k1", "mc40"):   # row 1 from the cache, row 5 computed alone: the same as in a joint call
        f = "probs" if m == "cvp_k1" else "draws"
        assert np.array_equal(b[m][f][0], a[m][f][1])
        c = EX.predict_examples(ad.model, 0, [5, 2], [m], CPU, cache=ad.dir() / "other.npz")
        assert np.array_equal(c[m][f][0], b[m][f][1])
    index, arrays = EX._load(EX.cache_path(ad.model, 0))
    assert sorted(arrays["mc40/ids"].tolist()) == [1, 3, 5]
    assert index["mc40"]["sources"] == {"predict_examples": [1, 3, 5]}


def test_store_and_stale_inputs(fake):
    ad = fake
    seeded = {"probs": np.full((2, ad.n_classes), 0.2, np.float32)}
    EX.store(ad.model, 0, "map", [4, 6], seeded, "elsewhere")
    out = EX.predict_examples(ad.model, 0, [6, 4, 0], ["map"], CPU)
    assert np.array_equal(out["map"]["probs"][:2], seeded["probs"])
    index, _ = EX._load(EX.cache_path(ad.model, 0))
    assert index["map"]["sources"] == {"elsewhere": [4, 6], "predict_examples": [0]}
    st = ad.testref_path(0).stat()
    os.utime(ad.testref_path(0), ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))   # a changed input: rows dropped
    out = EX.predict_examples(ad.model, 0, [4], ["map"], CPU)
    with np.load(ad.testref_path(0)) as z:
        assert np.array_equal(out["map"]["probs"], z["map_probs"][[4]])
    with pytest.raises(KeyError):
        EX.predict_examples(ad.model, 0, [ad.n + 3], ["map"], CPU)
