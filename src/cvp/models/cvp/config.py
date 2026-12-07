"""The moment-map configuration: which moment map each layer kind uses, and the process settings.

- The map enums (`ActivationMethod`, `LayerNormMethod`, ...) name the moment maps of each layer kind.
- `MapConfig` holds one choice per map field (`MAP_FIELDS`) and the process settings; `config` is the global one.
- `MapMixin`: a layer that reads its map fields from `maps` (the global config, or its own copy).
- `MapSet`, `attach`: per-layer map sets, so that one twin can mix moment maps and twins with different maps coexist.

    ms = MapSet("cvp", {lambda s: s.kind == "act" and s.block < 3: {"activation_method": "delta"}})
    twin = ad.make_twin(seed, dev, ms)      # configure(ms.base), build_twin, attach(twin, ms)
"""
import dataclasses
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from torch import nn


class _PicklableEnum(Enum):
    """Enum base that gives dill a non-recursive pickle path via (cls, value)."""
    def __reduce__(self):
        return (self.__class__, (self.value,))


class ActivationMethod(_PicklableEnum):
    """Methods for propagating variance through GELU activation.

    - MEAN: Apply activation only to mean (no variance propagation)
    - DELTA: Delta method approximation
    - EXACT: Closed-form for all activations; GELU uses exact second moment via bivariate normal CDF (Lemmas D.1 & D.2)
    - SHIFT: TLU only — shift input by τ, apply ReLU Gaussian integral with σ²_z = σ²_x + σ²_τ,
        shift output back; σ²_y = σ²_τ + σ²_w  (Cov[τ, ReLU(x−τ)] ignored)
    """
    MEAN = "mean"
    DELTA = "delta"
    EXACT = "exact"
    SHIFT = "shift"

class FinalSoftmaxApproximation(_PicklableEnum):
    """Methods for the final classification softmax over a logit ParamPair.

    - MEAN: Apply softmax only to the mean (ignores variance).
    - SAMPLING: Monte Carlo — draw final_softmax_samples from N(mean, var) and average.
    - PROBIT: Correct each logit mean by the probit approximation of E[σ(z_i)] =
        σ(μ_i / sqrt(1 + λ·σ²_i)), then apply softmax over the corrected values.
    - MF0: Mean-field zeroth-order approximation. For each class i, scale all logit means
        by τᵢ = 1/√(1 + λ·σᵢ²) and compute softmax; renormalise across classes.
    """
    MEAN = "mean"
    SAMPLING = "sampling"
    PROBIT = "probit"
    MF0 = "mf0"

class LayerNormMethod(_PicklableEnum):
    """Methods for propagating variance through layer normalization.

    - MEAN: Apply layernorm only to mean; output variance = 0
    - STREAMLINED: Simplified variance propagation (original streamlined approach)
    - MC_SAMPLING: Monte Carlo sampling (configured by layernorm_samples)
    - MF: CVP's mean-field map: the normaliser at E[x^2] = mean^2 + var
    """
    MEAN = "mean"
    STREAMLINED = "linear"
    SAMPLING = "sampling"
    MF = "mf"

class PoolMethod(_PicklableEnum):
    """The max-pooling maps: MEAN pools the mean (variance 0); MEAN_VAR pools the mean and gathers the input variance
    at the argmax; SAMPLING pools layernorm_samples draws."""
    MEAN = "mean"
    MEAN_VAR = "mean_var"
    SAMPLING = "sampling"

class AttentionVarianceStrategy(_PicklableEnum):
    """Strategies for propagating variance through scaled dot-product attention.

    - VALUE_ONLY: Q and K computed from means only (deterministic attention weights);
        only V uncertainty propagates to the output. Most efficient.
    - QK_THEN_DROP: Full variance propagated through Q/K projections and QK^T matmul,
        then zeroed before softmax. Same output means as VALUE_ONLY; useful for inspecting
        QK^T variance or as a base for future strategies that keep it.
    - DELTA: Full variance through Q/K projections and QK^T, then propagated through
        softmax via first-order delta method (Jacobian linearisation).
        Var[p_i] = p_i²·[σ²_i·(1-2p_i) + Σ_j p_j²·σ²_j]
        Output: out_var = p²⊗V_var + attn_var⊗V_mean²
    - SAMPLING: All inputs and weights sampled independently; empirical mean and variance
        computed from the resulting attention outputs. Uses config.attention_samples samples.
    - DETERMINISTIC: Fully deterministic — Q, K, and V all computed from means only;
        output is a ParamPair with zero variance.
    - SCORE_PROBIT: Closed-form mean and variance of the pre-softmax scores (see
        attention.attention_score_moments), then a mean-field/probit correction to the
        attention map: A = softmax(mu_S / sqrt(1 + λ·Var[S])). Downstream variance is
        value-only, as in VALUE_ONLY — only the map itself is corrected. Also applies the
        i==j mean correction that VALUE_ONLY drops. Cost tier via config.attention_score_tier.
    - SCORE_PROBIT_DELTA: As SCORE_PROBIT, but Var[A] from the softmax delta method is also
        propagated into the context, so attention-map uncertainty reaches the output.
    - QUERY_LIN: keys from the means (their variance dropped), query and value variance kept; the
        attention output is linearised in the query itself (attention.noisy_query_attention, map "lin"),
        so noise shared by a query's scores cancels in the softmax. Costs n²·d_head² extra per head.
    """
    VALUE_ONLY = "value_only"
    QK_THEN_DROP = "qk_then_drop"
    DELTA = "delta"
    SAMPLING = "sampling"
    DETERMINISTIC = "deterministic"
    SCORE_PROBIT = "score_probit"
    SCORE_PROBIT_DELTA = "score_probit_delta"
    QUERY_LIN = "query_lin"


@dataclass
class MapConfig:
    """The moment map of every layer kind (the MAP_FIELDS) and the process settings of the twins. An adapter's
    configure() writes the global `config`; a MapSet gives a layer its own copy (`attach`)."""
    activation_method: ActivationMethod = ActivationMethod.DELTA
    tlu_method: ActivationMethod = ActivationMethod.EXACT  # controls TLUCVP; default exact (Gaussian integral)
    layernorm_method: LayerNormMethod = LayerNormMethod.MF
    maxpool_method: PoolMethod = PoolMethod.MEAN_VAR
    residual_cov: float = 0.0 # for residual connections, in practice 0 has worked best
    attention_samples: int = 128 # draws of AttentionVarianceStrategy.SAMPLING
    layernorm_samples: int = 128 # how many MC samples used for layernorm approximation?
    final_softmax_method: FinalSoftmaxApproximation = FinalSoftmaxApproximation.SAMPLING
    final_softmax_samples: int = 1000 # MC samples for the final classification softmax
    final_softmax_chunk: int | None = int(os.environ.get("CVP_FINAL_SOFTMAX_CHUNK", "100")) or None # draws evaluated
    # at a time (None: all at once); the same estimator, less memory. CVP_FINAL_SOFTMAX_CHUNK=0: off (BEiT-3 compile probe)
    activation_chunk: int | None = int(os.environ.get("CVP_ACTIVATION_CHUNK", "32")) or None # inputs of the batch an
    # activation map evaluates at a time (None: all); the same values, less memory. CVP_ACTIVATION_CHUNK=0: off
    lora_collapsed: bool = False # LoRALinearCVP: the prior map (Streamlining on LoRA posteriors) — the merged weight W + s B A with independent entries, Var y = Var x @ (W + s B A)^2 + (Var x + E[x]^2) @ Var(s B A)
    lora_rank_covariance: bool = False # LoRALinearCVP, diagonal posteriors: carry the r x r covariance of z = A x (exact for a diagonal input) instead of treating its components as independent
    layernorm_T_input: int = 1 # temperature for layernorm input variance
    layernorm_T_output: int = 1 # temperature for layernorm output variance
    attention_strategy: AttentionVarianceStrategy = AttentionVarianceStrategy.VALUE_ONLY
    fused_attention: bool = os.environ.get("CVP_FUSED_ATTENTION", "1") == "1" # VALUE_ONLY attention at inference through
    # fused attention kernels (attention.fused_value_only): the same values without an n x n matrix; calls that need gradients (the scale
    # fits) and CPU tensors keep the explicit path. On by default; CVP_FUSED_ATTENTION=0: off
    fused_output_draws: bool = os.environ.get("CVP_FUSED_OUTPUT_DRAWS", "1") == "1" # the sampled output's chunks as one
    # fused kernel each at inference (_fused_chunk_sum); CVP_FUSED_OUTPUT_DRAWS=0: the eager loop
    moment_ops: frozenset = frozenset(os.environ.get("CVP_MOMENT_OPS", "").split(",")) - {""} # exact maps that run as
    # opaque fused kernels at inference (compiled.moment_op_applies; keys gelu / relu / tanh / heaviside / tlu). Off by
    # default: the GELU op saves 24-32 % memory on the ViTs but crashes under CUDA graphs in the graph-broken VLM
    # pipelines; CVP_MOMENT_OPS=gelu: on
    attention_value_covariance: bool = False # add the cross-token Cov[V_j, V_k] term dropped by A @ V (deterministic-map strategies only)
    attention_score_tier: int = 2 # SCORE_PROBIT*: 1 = weight-uncertainty term only (~3x QK^T), 2 = full (~3H x)
    attention_score_diag_correction: bool = True # SCORE_PROBIT*: apply the i==j mean correction (Sec 3.2 of the spec)
    mean_forward_mode: bool = False # if True, each moment-map layer runs a plain deterministic forward on its parameter means (no variance propagation); MC noise comes from cvp.sampling.FlatSampler writing draws into the mean params externally


# The global MapConfig: the adapters' configure() write it, every layer without its own maps reads it
config = MapConfig()

# The fields that choose a moment map. A layer reads them from its own `maps` (MapMixin); every other field is a
# process setting (chunk sizes, fused kernels, mean_forward_mode) that the layers read from the global config.
MAP_FIELDS = ("activation_method", "tlu_method",
    "layernorm_method", "layernorm_samples", "maxpool_method", "attention_samples",
    "attention_strategy", "attention_score_tier", "attention_score_diag_correction", "attention_value_covariance",
    "final_softmax_method", "final_softmax_samples", "lora_collapsed",
    "lora_rank_covariance")


class MapMixin:
    """A layer that reads its map fields from `maps`: the global config (read at call time) until set_maps gives
    it its own MapConfig. MAP_KIND names the layer's kind for a MapSet's selectors (cvp.models.cvp.config)."""
    maps: MapConfig = config
    MAP_KIND = ""

    def set_maps(self, maps: MapConfig) -> None:
        self.maps = maps


# Inductor stores the intermediates of any pointwise expression longer than 30 operations (its GPU default), which for
# the exact moment maps (GELU, TLU) costs memory of the activations' size per stored term; with a high threshold each
# moment map stays one fused kernel. Values unchanged (the same operations); set once for every compiled model of the
# process, MAP included. The LLM venvs (torch 2.2) import this module without compiling and lack the setting.
import torch._inductor.config as _inductor_config

if hasattr(_inductor_config, "realize_opcount_threshold"):
    _inductor_config.realize_opcount_threshold = 10_000


@dataclass(frozen=True)
class MapSite:
    """One layer that reads map fields: its module path in the twin, its kind (the class's MAP_KIND: act, norm, pool,
    attn, block, head, linear, conv, embed, lora) and its block (the first integer of the path, -1 if none)."""
    name: str
    kind: str
    block: int


@dataclass(frozen=True)
class MapSet:
    """The adapter's named map set `base`, with `overrides` {selector(MapSite) -> {map field: value}} applied in
    order; a value is the field's enum or its string value. name: a label for the set (the method suffix)."""
    base: str
    overrides: Mapping[Callable[[MapSite], bool], Mapping[str, object]] = field(default_factory=dict)
    name: str = ""


def _block(path: str) -> int:
    m = re.search(r"(?:^|\.)(\d+)(?:\.|$)", path)
    return int(m.group(1)) if m else -1


def map_sites(twin: nn.Module) -> list[tuple[MapSite, nn.Module]]:
    """(MapSite, layer) of every map-reading layer of the twin, in module order."""
    return [(MapSite(name, m.MAP_KIND, _block(name)), m) for name, m in twin.named_modules()
        if isinstance(m, MapMixin)]


def _value(name: str, value):
    if name not in MAP_FIELDS:
        raise KeyError(f"{name!r} is no map field (config.MAP_FIELDS)")
    kind = type(getattr(config, name))
    return kind(value) if issubclass(kind, Enum) else value


def attach(twin: nn.Module, maps: MapSet) -> nn.Module:
    """Give every map-reading layer of `twin` its own maps: the global map fields now, updated by the overrides
    that select it. Raises if an override names an unknown field or selects no layer. Returns the twin."""
    base = {f: getattr(config, f) for f in MAP_FIELDS}
    overrides = [(sel, {k: _value(k, v) for k, v in upd.items()}) for sel, upd in maps.overrides.items()]
    sites = map_sites(twin)
    if not sites:
        raise ValueError(f"{type(twin).__name__} has no map-reading layer")
    shared: dict[tuple, MapConfig] = {}   # one MapConfig per distinct set of field values
    used = [False] * len(overrides)
    for site, layer in sites:
        fields = dict(base)
        for i, (sel, upd) in enumerate(overrides):
            if sel(site):
                fields.update(upd)
                used[i] = True
        key = tuple(fields[f] for f in MAP_FIELDS)
        if key not in shared:
            shared[key] = dataclasses.replace(config, **fields)
        layer.set_maps(shared[key])
    if not all(used):
        raise ValueError(f"map set {maps.name or maps.base!r}: override {used.index(False)} selects no layer")
    return twin


def maps_of(twin: nn.Module) -> dict[str, dict[str, object]]:
    """{layer path: {map field: value}} of every map-reading layer (a layer still on the global config included)."""
    return {s.name: {f: getattr(m.maps, f) for f in MAP_FIELDS} for s, m in map_sites(twin)}
