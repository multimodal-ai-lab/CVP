"""CPU contract of every adapter, metadata only (no checkpoint is loaded): the model table registers each model once and
keeps the old registrations; each adapter has the required attributes, its seeds, cvp_placement and MC draws from the
table, every file under its report directory, a valid head and MC configuration, and the sites of its twin where they
come from metadata."""
from pathlib import Path

import pytest
import torch

from cvp.evaluation import reports
from cvp.model_table import MODELS
from cvp.pipeline import adapters, placement as P
from cvp.pipeline.adapters.base import FITTED_METHODS, ModelAdapter, Resources
from cvp.pipeline.adapters.spec import SpecAdapter

OLD_FAMILIES = {   # adapters._FAMILIES before the model table: model id -> (family, build argument), under the
    #                 current ids
    **{f"{d}_{m}_ivon": ("cnn", (d, m)) for d in ("cifar10", "cifar100", "tinyimagenet")
        for m in ("resnet20", "preresnet110", "resnet18wide", "densenet121")},
    "cifar100_vitti4_ivon": ("vit", "vitti4"), "cifar100_vits4_ivon": ("vit", "vits4"),
    **{f"{s}_vitb16_ivon": ("vitb", f"{s}_full") for s in ("dtd", "resisc45", "isic2019", "eyepacs")},
    **{f"{s}_vitb16_last2_ivon": ("vitb", f"{s}_last2") for s in ("dtd", "resisc45")},
    "isic2019_resnet18_ivon": ("medcnn", "isic2019"), "imagenet_resnet50_ivon": ("rn50", None),
    "cifar10_vitsubtiny_ivon": ("vit_calib", None), "cifar100_vitb16_ivon": ("vit_calib", None),
    "nlvr2_beit3_ivon": ("vlm", None), "vqav2_vilt_ivon": ("vlm", None), "vqav2_beit3_ivon": ("vlm", None),
    "cifar100_vitb16_laplace": ("laplace", None),
    **{m: ("llm", None) for m in ("obqa_llama2_lora_ivon", "arcc_llama2_lora_ivon",
        "obqa_llama2_lora_blob", "arcc_llama2_lora_blob")},
}
REQUIRED = {   # attribute -> its type
    "model": str, "head": str, "seeds": tuple, "n_classes": int, "methods": tuple, "head_attr": str,
    "lora_patterns": tuple, "mc_batch": int, "teacher_draws": int, "ref_draws": int, "score_batch": int,
    "fit_batch": int, "accum": int, "num_workers": int, "m_values": tuple, "cvp_placement": str, "map_sets": tuple,
    "scale_acts": tuple, "capture_steps": tuple, "posterior": str, "draw_chunk": int, "resources_": Resources,
}
IN_PROCESS = ("load", "checkpoint", "configure", "build_twin", "sites")   # what a family with an in-process twin defines
SITES_FROM_METADATA = {"vit", "vitb", "rn50", "vit_calib", "laplace"}   # sites() without a checkpoint (the CNNs,
#                                                                         the medical CNN and the VLMs read one)


@pytest.fixture(autouse=True)
def no_checkpoint_load(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("torch.load in the adapter contract")

    monkeypatch.setattr(torch, "load", refuse)


def test_table_keeps_the_old_registrations():
    assert reports.REPORT_DIRS == {m: f"results/{m}" for m in MODELS} and len(MODELS) == 32
    assert {m: (row.family, row.arg) for m, row in MODELS.items()} == OLD_FAMILIES
    assert adapters.ids() == list(MODELS)


@pytest.mark.parametrize("model", adapters.ids())
def test_adapter_contract(model):
    ad, row = adapters.get(model), MODELS[model]
    for attr, kind in REQUIRED.items():
        assert isinstance(getattr(ad, attr), kind), f"{attr}: {getattr(ad, attr)!r}"
    for k in adapters.FROM_TABLE:
        assert getattr(ad, k) == getattr(row, k), k
    assert ad.model == model and ad.seeds and ad.n_classes > 1 and ad.mc_batch > 0
    assert ad.fit_batch * ad.accum == (4 if ad.head == "choice" else 256)   # the LLMs: 4 prompts a step
    assert ad.fit_n == "all" or isinstance(ad.fit_n, int)
    assert ad.cvp_placement in ("all_sites", "layer_noattn")
    assert {"capture", "fit", "score"} <= set(ad.resources().seconds)

    # head
    assert ad.head in reports.HEADS and set(ad.methods) <= set(reports.PAPER_METHODS)
    assert not set(ad.methods) & set(reports.NOT_APPLICABLE.get(ad.head, {}))

    # every file under the report directory
    assert ad.dir() == reports.REPO / row.report_dir
    for s in ad.seeds:
        paths = ad.paths(s)
        assert {f"fit_{a}" for a in ad.methods if a in FITTED_METHODS} <= set(paths)
        assert all(p.parent == ad.dir() for p in paths.values()), paths
        assert isinstance(ad.checkpoint(s), Path)

    # MC configuration: the draws name the pipeline's files; a spec model's stored captures resolve at them
    assert ad.testref_path(ad.seeds[0]).name == f"test_ref_seed{ad.seeds[0]}_mc{ad.ref_draws}.npz"
    assert max(ad.m_values) <= ad.ref_draws
    if isinstance(ad, SpecAdapter):
        for s in ad.seeds:
            assert ad.test_capture(s).draws >= ad.ref_draws and ad.train_capture(s).draws >= ad.teacher_draws

    # the twin: an in-process family defines it; its sites where they come from metadata
    if ad.venv is not None:
        return
    for name in IN_PROCESS:
        assert getattr(type(ad), name) is not getattr(ModelAdapter, name), f"{name} not defined"
    assert set(ad.map_sets) >= {"cvp", "streamlining"} and "scale" in ad.scale_acts
    if row.family in SITES_FROM_METADATA:
        sites = ad.sites(ad.seeds[0])
        assert sites and all(isinstance(x, P.Site) for x in sites)
        assert len({x.name for x in sites}) == len(sites)
        assert any(P.mask(sites, P.PLACEMENTS[ad.cvp_placement]))
