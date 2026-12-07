"""The pipeline's one FLOP counter: every cost column, plan cost and FLOP table counts with count().

count(fn) runs fn once under no_grad and counts every aten op it dispatches:
- matmul class ops (mm, bmm, addmm, baddbmm, convolution, scaled-dot-product attention: torch's flop_registry) at
    2 x multiply-accumulates, as torch.utils.flop_counter counts them;
- every other op that computes (elementwise ops, reductions, softmax, norms, erf / exp / log in the moment maps,
    random draws) at 1 FLOP per output element, so a reduction counts its outputs, not its inputs;
- views and pure data movement (MOVE: copies, concatenation, indexing, fills, allocation) at 0.

    from cvp.pipeline.flops import count
    rel = count(lambda: twin(x1))[0] / count(lambda: net(x1))[0]
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import flop_registry

aten = torch.ops.aten
MOVE = {aten.clone, aten.copy_, aten._to_copy, aten.cat, aten.stack, aten.index, aten.index_select, aten.gather,
    aten.scatter, aten.fill_, aten.zero_, aten.empty, aten.empty_like, aten.empty_strided, aten.zeros, aten.zeros_like,
    aten.ones, aten.ones_like, aten.full, aten.full_like, aten.new_empty, aten.new_empty_strided, aten.new_zeros,
    aten.new_ones, aten.new_full, aten.lift_fresh, aten.lift_fresh_copy, aten.detach, aten.repeat,
    aten.constant_pad_nd, aten.arange, aten.scalar_tensor, aten._local_scalar_dense}


class _Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        op = func.overloadpacket
        if op in flop_registry:
            self.total += flop_registry[op](*args, **kwargs, out_val=out)
        elif not func.is_view and op not in MOVE:
            self.total += sum(t.numel() for t in tree_leaves(out) if isinstance(t, torch.Tensor))
        return out


def count(fn) -> tuple[int, object]:
    """(FLOPs of one call of fn under the rule above, fn's return value)."""
    with torch.no_grad(), _Count() as c:
        out = fn()
    return c.total, out
