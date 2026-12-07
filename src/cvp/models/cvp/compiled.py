"""Exact moment maps as opaque compiled ops (inference): `activation_moments`, `tlu_moments`, `prewarm`, and the
switch `moment_op_applies` (config.moment_ops).

The `torch.library` custom ops are registered on first use (`_ops`): they need torch >= 2.4, and the LLM venvs import
this package on torch 2.2 without ever calling them.

    mean, var = activation_moments(m, v, "gelu") if moment_op_applies("gelu", m, v) else gelu_moments(m, v)
"""
import torch

from cvp.models.cvp.attention import can_fuse
from cvp.models.cvp.config import config

# ── Exact moment maps as opaque fused kernels (inference) ─────────────────────────────────────────────────────────
#
# Inductor stores every term of a pointwise expression that is read more than a few times. The long exact moment maps
# (the GELU's Owen's-T form above all) reuse their terms often, so a model compiled as a whole keeps several
# activation-sized intermediates per layer alive; raising the read thresholds for the whole model costs time and memory
# elsewhere. So an exact key can run as its own custom op: the body is the shipped formula, unchanged, compiled
# separately with every store-vs-recompute threshold raised (one kernel, intermediates in registers), and the
# surrounding model sees one opaque step. The price is one extra memory round trip of the layer's input and output.
# Values equal the shipped formula up to floating-point rounding. The
# op has no autograd, so moment_op_applies admits only calls that need no gradient; which maps use it is
# config.moment_ops (the short ReLU / TLU formulas gain little, so they stay inline by default).

_OPAQUE_CONFIG = {"realize_opcount_threshold": 10_000, "realize_reads_threshold": 64, "realize_acc_reads_threshold": 64}
_COMPILED: dict = {}


def moment_op_applies(key: str, *tensors: torch.Tensor) -> bool:
    """`key` runs as an opaque fused op here: listed in config.moment_ops, CUDA, a kernel dtype, no gradient."""
    return key in config.moment_ops and can_fuse(*tensors) and tensors[0].dtype == torch.float32


def _run(key, make_body, *args, flat: bool = False):
    """make_body()(*args) compiled once per key, on its own, under _OPAQUE_CONFIG, with dynamic shapes: one kernel
    serves every input size, so prewarm can compile it before a model runs (a compilation inside the first forward of a
    model that torch.compile splits into several CUDA graphs invalidates the outputs those graphs still hold)."""
    import torch._inductor.config as inductor_config
    if key not in _COMPILED:   # flat (1-D float32 CUDA inputs, the activation maps): one graph for every size, its
        # guards dropped, so that no caller state (grad / inference mode, torch-function modes) can force a recompile
        # inside a model's forward; the body is elementwise, so the flattened call computes the same values
        opts = {"guard_filter_fn": torch.compiler.skip_all_guards_unsafe} if flat else None
        _COMPILED[key] = torch.compile(make_body(), dynamic=True, options=opts)
    # torch-function modes off: a caller's mode (e.g. a torch.device context) changes the compiled body's global-state
    # guard, and the recompile would happen inside the model's forward, which prewarm exists to avoid
    with inductor_config.patch(_OPAQUE_CONFIG), torch._C.DisableTorchFunction():
        return _COMPILED[key](*args)


_WARMED: set = set()


def prewarm(key: str) -> None:
    """Compile the opaque op of activation key `key` now (CUDA, float32), so that no compilation happens inside a
    model's forward; once per process. A no-op where the op does not apply."""
    if key in _WARMED or key not in config.moment_ops or not torch.cuda.is_available():
        return
    _WARMED.add(key)
    with torch.no_grad():   # the op flattens its inputs: one 1-D graph serves every shape
        m = torch.randn(37, device="cuda")
        activation_moments(m, torch.rand_like(m), key)


def activation_moments(m: torch.Tensor, v: torch.Tensor, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The opaque op of activation key `key` (activations.EXACT_BY_KEY)."""
    return _ops()["activation"](m, v, key)


def tlu_moments(m: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, tau_var: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
    """The opaque op of TLUCVP's moments (its map read from config.tlu_method)."""
    return _ops()["tlu"](m, v, tau, tau_var)


def _activation_body(key: str):
    from cvp.models.cvp.activations import EXACT_BY_KEY
    return EXACT_BY_KEY[key]


def _tlu_body(m, v, tau, tau_var):
    from types import SimpleNamespace

    from cvp.models.cvp.activations import TLUCVP
    return TLUCVP._moments_math(SimpleNamespace(tau=tau, tau_var=tau_var, _phi=TLUCVP._phi, maps=config), m, v)


_OPS: dict = {}


def _ops() -> dict:
    """The custom ops "activation" and "tlu", registered with torch.library on the first call: each runs its exact
    map's body through _run, as one kernel."""
    if _OPS:
        return _OPS

    @torch.library.custom_op("cvp::activation_moments", mutates_args=())
    def activation_moments_op(m: torch.Tensor, v: torch.Tensor, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        mean, var = _run(("activation", key), lambda: _activation_body(key), m.reshape(-1), v.reshape(-1), flat=True)
        return mean.view(m.shape), var.view(v.shape)

    @activation_moments_op.register_fake
    def _(m, v, key):
        return torch.empty_like(m), torch.empty_like(v)

    @torch.library.custom_op("cvp::tlu_moments", mutates_args=())
    def tlu_moments_op(m: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, tau_var: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run("tlu", lambda: _tlu_body, m, v, tau, tau_var)

    @tlu_moments_op.register_fake
    def _(m, v, tau, tau_var):
        return torch.empty_like(m), torch.empty_like(v)

    _OPS.update(activation=activation_moments_op, tlu=tlu_moments_op)
    return _OPS
