"""CPU: MapSet twins (cvp.models.cvp.config) on random-init twins of every family with a CPU twin: the converted twins
(twin_fixtures.build, the VLMs included) and the LLM twin.

For each model and each of its adapter's map sets: the twin with the map set attached gives, bit for bit, the mean
and variance of the twin built the old way (configure, then build), also after the global config moved to every other
map set (its layers read no global map field). The VLMs compare the logit pair (the pipeline's twin output): their
readout follows twin-module globals (FINAL_SIGMOID), not map fields. Further: a
per-layer mix runs and differs from both pure sets, two twins with different maps coexist, and a bad override
raises.
"""
import sys
from pathlib import Path

import pytest
import torch
from twin_fixtures import build, convert

from cvp.models.cvp.config import MapSet, attach, map_sites, maps_of
from cvp.pipeline import adapters

ADAPTER_OF = {"resnet20": "cifar10_resnet20_ivon",
    "vitb": "dtd_vitb16_ivon", "medcnn": "isic2019_resnet18_ivon",
    "vitsubtiny": "cifar10_vitsubtiny_ivon", "vitb16": "cifar100_vitb16_ivon",
    "nlvr2": "nlvr2_beit3_ivon", "vilt": "vqav2_vilt_ivon", "beitvqa": "vqav2_beit3_ivon",
    "llm": "obqa_llama2_lora_ivon"}


def _noisy(twin: torch.nn.Module) -> torch.nn.Module:
    """Random positive posterior variances in every *_var tensor (random-init twins hold zeros)."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, t in [*twin.named_parameters(), *twin.named_buffers()]:
            if name.endswith("_var") and t.is_floating_point():
                t.copy_(torch.rand(t.shape, generator=g, dtype=t.dtype) * 1e-3)
    return twin.eval()


def _converted(kind: str):
    """A converted twin (twin_fixtures.build) and its input."""
    net, vd, x, *_ = build(kind)
    return convert(kind, net, vd, x), x


def _llm(ad):
    """The tiny LoRA Llama of tests/core/test_llama_cvp under the adapter's configured RULES entry."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "core"))
    from test_llama_cvp import SCALING, _tiny

    from cvp.models.twins.llama import LlamaCVP
    from cvp.pipeline.adapters.llm import RULES
    model, post, ids, am = _tiny()
    lora = [{k: tuple(v) for k, v in d.items()} for d in post]
    return LlamaCVP(model.model, model.lm_head.weight, lora, SCALING, model.model.rotary_emb.inv_freq,
        *RULES[ad.rules][:3]), (ids, am)


BUILD = {"resnet20": lambda ad: _converted("resnet20"), "medcnn": lambda ad: _converted("resnet18_224"),
    "vitb": lambda ad: _converted("vitb"), "vitsubtiny": lambda ad: _converted("vitsubtiny"),
    "vitb16": lambda ad: _converted("vitb16"), "nlvr2": lambda ad: _converted("beitnlvr2"),
    "vilt": lambda ad: _converted("viltvqa"), "beitvqa": lambda ad: _converted("beitvqa"), "llm": _llm}
SLOW = {"resnet20"}


def _run(twin, x) -> tuple:
    torch.manual_seed(7)   # a sampled readout inside the twin draws the same numbers
    with torch.no_grad():
        out = twin(*x) if isinstance(x, tuple) else twin(x)
    return out.mean, out.var


def _same(a: tuple, b: tuple) -> bool:
    """Bit for bit (a NaN equals the same NaN)."""
    return len(a) == len(b) and all(p.dtype == q.dtype and p.shape == q.shape
        and torch.equal(p.contiguous().view(torch.uint8), q.contiguous().view(torch.uint8)) for p, q in zip(a, b))


def _build(key: str, ad, rules: str):
    ad.configure(rules)
    twin, x = BUILD[key](ad)
    return _noisy(twin), x


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in SLOW else k for k in BUILD])
def test_attached_map_sets_are_bit_identical(key):
    """Every map set: the attached twin equals the configured twin, under the global config of every map set."""
    ad = adapters.get(ADAPTER_OF[key])
    for rules in ad.map_sets:
        ref, x = _build(key, ad, rules)
        want = _run(ref, x)
        assert all(torch.isfinite(t).all() for t in want), (key, rules)
        twin, _ = _build(key, ad, rules)
        attach(twin, MapSet(rules))
        for other in (rules, *ad.map_sets):
            ad.configure(other)
            assert _same(_run(twin, x), want), (key, rules, other)


def test_per_layer_mix_runs_and_differs():
    """Delta activations in the first block, CVP's maps elsewhere: neither pure map set's output."""
    ad = adapters.get("cifar10_vitsubtiny_ivon")
    mix = MapSet("cvp", {lambda s: s.kind == "act" and s.block == 0: {"activation_method": "delta"}}, "mix")
    twin, x = _build("vitsubtiny", ad, "cvp")
    attach(twin, mix)
    acts = {s.name: m.maps.activation_method.value for s, m in map_sites(twin) if s.kind == "act"}
    first = "net.blocks.0.ffn.gelu"
    assert acts[first] == "delta" and {v for k, v in acts.items() if k != first} == {"exact"}
    got = _run(twin, x)
    assert torch.isfinite(got[1]).all()
    for rules in ("cvp", "streamlining"):
        pure, _ = _build("vitsubtiny", ad, rules)
        assert not _same(_run(pure, x), got), rules


def test_two_twins_coexist():
    """A CVP twin and a Streamlining twin in one process, called in turn, each give its own configured output."""
    ad = adapters.get("cifar10_resnet20_ivon")
    want = {}
    for rules in ("cvp", "streamlining"):
        twin, x = _build("resnet20", ad, rules)
        want[rules] = _run(twin, x)
    a, _ = _build("resnet20", ad, "cvp")
    attach(a, MapSet("cvp"))
    b, _ = _build("resnet20", ad, "streamlining")
    attach(b, MapSet("streamlining"))
    assert not _same(want["cvp"], want["streamlining"])
    for _ in range(2):
        assert _same(_run(a, x), want["cvp"]) and _same(_run(b, x), want["streamlining"])
    assert {r["tlu_method"].value for r in maps_of(a).values()} == {"shift"}


def test_bad_overrides_raise():
    ad = adapters.get("cifar10_resnet20_ivon")
    twin, _ = _build("resnet20", ad, "cvp")
    with pytest.raises(KeyError, match="no map field"):
        attach(twin, MapSet("cvp", {lambda s: True: {"activation_chunk": 4}}))
    with pytest.raises(ValueError, match="selects no layer"):
        attach(twin, MapSet("cvp", {lambda s: s.kind == "attn": {"attention_strategy": "delta"}}))
