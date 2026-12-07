"""`ParamPair`, the (mean, variance) pair every moment map takes and returns, and its helpers.

- `ParamPair`: elementwise mean and variance of a diagonal Gaussian; arithmetic and matmul propagate both.
- `residual`, `chunked_over_batch`: the pair operations the layers share.
- `sample_param_pair`, `calculate_dist_from_samples`: draws from a pair and the moments of draws.
"""
import logging
from dataclasses import dataclass, field

import torch

from cvp.models.cvp.config import config

logger = logging.getLogger(__name__)
# torch.compiler.is_compiling arrived in torch 2.3; the IVON-LoRA venv runs torch 2.2 (cvp.pipeline's LLM runner)
is_compiling = torch.compiler.is_compiling if hasattr(torch.compiler, "is_compiling") else torch._dynamo.is_compiling


@dataclass
class ParamPair:
    mean: torch.FloatTensor
    var: torch.FloatTensor
    # True only on a pair built by from_mean with zero variance (an input image, a deterministic attention output):
    # the linear and conv maps then skip the products with the zero input variance, which a FLOP count would
    # otherwise charge. Any operation returns a pair without it, so a pair carries it only where it is known.
    zero_var: bool = field(default=False, repr=False, compare=False)

    @classmethod
    def from_mean(cls, mean: torch.FloatTensor, var_init: float = 0) -> "ParamPair":
        return cls(mean=mean, var=torch.full_like(mean, var_init), zero_var=var_init == 0)

    def __iter__(self):
        # HuggingFace's ModelOutput.__post_init__ calls iter() on the first field to detect
        # sequence-like outputs. Yielding the two tensors lets Dynamo trace the loop; both
        # are tensors so HF's is_tensor() check suppresses any side-effects.
        return iter((self.mean, self.var))

    def __add__(self, other: "ParamPair | torch.Tensor | float | int") -> "ParamPair":
        if isinstance(other, ParamPair):
            return ParamPair(mean=self.mean + other.mean, var=self.var + other.var)
        elif isinstance(other, (torch.Tensor, float, int)):
            # Adding a deterministic constant only affects the mean, not the variance
            return ParamPair(mean=self.mean + other, var=self.var)
        return NotImplemented

    def __radd__(self, other: "torch.Tensor | float | int") -> "ParamPair":
        # For tensor + ParamPair, delegate to __add__
        if isinstance(other, (torch.Tensor, float, int)):
            return self.__add__(other)
        return NotImplemented

    # ------------------------------------------------------------------
    # Properties delegated from mean (var must have the same shape)
    # ------------------------------------------------------------------

    @property
    def shape(self) -> torch.Size:
        return self.mean.shape

    @property
    def ndim(self) -> int:
        return self.mean.ndim

    @property
    def dtype(self) -> torch.dtype:
        return self.mean.dtype

    # ------------------------------------------------------------------
    # Methods that query shape/size (pass-through to mean only)
    # ------------------------------------------------------------------

    def size(self, dim: int | None = None) -> "torch.Size | int":
        return self.mean.size() if dim is None else self.mean.size(dim)

    def dim(self) -> int:
        return self.mean.dim()

    def numel(self) -> int:
        return self.mean.numel()

    # ------------------------------------------------------------------
    # Shape-manipulation methods (applied identically to mean and var)
    # These are defined explicitly so torch.compile always sees stable
    # function objects — __getattr__ closures are recreated on every call
    # which causes guard failures and recompile-limit exhaustion.
    # ------------------------------------------------------------------

    def view(self, *shape) -> "ParamPair":
        return ParamPair(self.mean.view(*shape), self.var.view(*shape))

    def reshape(self, *shape) -> "ParamPair":
        return ParamPair(self.mean.reshape(*shape), self.var.reshape(*shape))

    def transpose(self, dim0: int, dim1: int) -> "ParamPair":
        return ParamPair(self.mean.transpose(dim0, dim1), self.var.transpose(dim0, dim1))

    def permute(self, *dims) -> "ParamPair":
        return ParamPair(self.mean.permute(*dims), self.var.permute(*dims))

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "ParamPair":
        return ParamPair(self.mean.flatten(start_dim, end_dim), self.var.flatten(start_dim, end_dim))

    def unsqueeze(self, dim: int) -> "ParamPair":
        return ParamPair(self.mean.unsqueeze(dim), self.var.unsqueeze(dim))

    def expand(self, *sizes) -> "ParamPair":
        return ParamPair(self.mean.expand(*sizes), self.var.expand(*sizes))

    def contiguous(self, memory_format=torch.contiguous_format) -> "ParamPair":
        return ParamPair(
            self.mean.contiguous(memory_format=memory_format),
            self.var.contiguous(memory_format=memory_format),
        )

    def type_as(self, tensor: "torch.Tensor | ParamPair") -> "ParamPair":
        ref = tensor.mean if isinstance(tensor, ParamPair) else tensor
        return ParamPair(self.mean.type_as(ref), self.var.type_as(ref))

    def float(self) -> "ParamPair":
        return ParamPair(self.mean.float(), self.var.float())

    def to(self, *args, **kwargs) -> "ParamPair":
        return ParamPair(self.mean.to(*args, **kwargs), self.var.to(*args, **kwargs))

    def masked_fill(self, mask: torch.Tensor, value: float) -> "ParamPair":
        return ParamPair(
            self.mean.masked_fill(mask, value),
            self.var.masked_fill(mask, 0.0),  # zero variance on masked entries
        )

    def masked_fill_(self, mask: torch.Tensor, value: float) -> "ParamPair":
        self.mean.masked_fill_(mask, value)
        self.var.masked_fill_(mask, 0.0)
        return self

    # ------------------------------------------------------------------
    # Fallback for any other tensor method (should rarely fire)
    # ------------------------------------------------------------------

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(f"'ParamPair' object has no attribute '{name}'")

        if hasattr(self.mean, name):
            logger.debug("[ParamPair] unexpected delegation of '%s' to mean/var — consider adding an explicit method", name)

            def wrapper(*args, **kwargs):
                mean_result = getattr(self.mean, name)(*args, **kwargs)
                var_result = getattr(self.var, name)(*args, **kwargs)
                if isinstance(mean_result, torch.Tensor):
                    return ParamPair(mean_result, var_result)
                if isinstance(mean_result, (tuple, list)) and isinstance(var_result, (tuple, list)):
                    return tuple(ParamPair(m, v) for m, v in zip(mean_result, var_result))
                raise TypeError(f"Unsupported return type from method '{name}': {type(mean_result)}")

            return wrapper

        raise AttributeError(f"'ParamPair' object has no attribute '{name}'")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if not all(issubclass(t, ParamPair) for t in types):
            return NotImplemented

        # func is a dynamo BuiltinVariable wrapper — identity/hash comparison (func in set)
        # never matches. Use __name__ string comparison instead, which dynamo CAN evaluate.
        _name = getattr(func, '__name__', '') or getattr(func, '__qualname__', '')

        if _name in ('cat', 'stack'):
            return ParamPair(func([x.mean for x in args[0]], **kwargs), func([x.var for x in args[0]], **kwargs))

        if _name in ('split', 'chunk'):
            input_pp, *rest = args
            mean_chunks = func(input_pp.mean, *rest, **kwargs)
            var_chunks = func(input_pp.var, *rest, **kwargs)
            return tuple(ParamPair(m, v) for m, v in zip(mean_chunks, var_chunks))

        if _name in ('bmm', 'matmul', 'mm', '__matmul__', '__rmatmul__'):
            a, b = args[0], args[1]
            return a.__matmul__(b) if isinstance(a, ParamPair) else b.__rmatmul__(a)

        if _name == 'type_as':
            ref = args[1]
            return args[0].type_as(ref.mean if isinstance(ref, ParamPair) else ref)

        if _name == 'dropout':
            return args[0]

        if _name in ('add', '__add__', '__radd__'):
            a, b = args[0], args[1]
            alpha = kwargs.get('alpha', 1)
            if alpha != 1:
                b = ParamPair(b.mean * alpha, b.var * (alpha**2)) if isinstance(b, ParamPair) else b * alpha
            if isinstance(a, ParamPair) and isinstance(b, ParamPair):
                return ParamPair(a.mean + b.mean, a.var + b.var)
            elif isinstance(a, ParamPair):
                return ParamPair(a.mean + b, a.var)
            else:
                return ParamPair(a + b.mean, b.var)

        if _name in ('sub', '__sub__', '__rsub__'):
            a, b = args[0], args[1]
            alpha = kwargs.get('alpha', 1)
            if isinstance(a, ParamPair) and isinstance(b, ParamPair):
                return ParamPair(a.mean - alpha * b.mean, a.var + (alpha**2) * b.var)
            elif isinstance(a, ParamPair):
                return ParamPair(a.mean - alpha * b, a.var)
            else:
                return ParamPair(a - alpha * b.mean, (alpha**2) * b.var)

        if _name in ('mul', '__mul__', '__rmul__'):
            a, b = args[0], args[1]
            if isinstance(a, ParamPair) and isinstance(b, ParamPair):
                return ParamPair(
                    a.mean * b.mean,
                    a.var * (b.var + b.mean**2) + (a.mean**2) * b.var,
                )
            elif isinstance(a, ParamPair):
                return ParamPair(a.mean * b, a.var * (b**2))
            else:
                return ParamPair(a * b.mean, (a**2) * b.var)

        if _name in ('div', 'true_divide', '__truediv__', '__rtruediv__'):
            a, b = args[0], args[1]
            if isinstance(a, ParamPair):
                return ParamPair(a.mean / b, a.var / (b**2))
            return NotImplemented

        if _name in ('pow', '__pow__', '__rpow__'):
            a, b = args[0], args[1]
            if isinstance(a, ParamPair) and isinstance(b, (int, float)):
                return ParamPair(a.mean**b, a.var * (b**2) * (a.mean ** (2 * (b - 1))))
            return NotImplemented

        raise RuntimeError(f"[ParamPair.__torch_function__] unhandled: name={_name!r} func={func!r}")

    def __matmul__(self, other):
        if isinstance(other, ParamPair):
            output_mean = self.mean @ other.mean
            if self.zero_var:   # Var[X] = 0: only the weights' variance reaches the output
                return ParamPair(mean=output_mean, var=(self.mean * self.mean) @ other.var)
            output_var = self.var @ (other.var + other.mean * other.mean) + (self.mean * self.mean) @ other.var
            return ParamPair(
                mean=output_mean,
                var=output_var,
            )

        elif isinstance(other, torch.Tensor):
            if self.zero_var:
                return ParamPair.from_mean(self.mean @ other)
            return ParamPair(
                mean=self.mean @ other,
                var=self.var @ (other**2),
            )
        return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(other, torch.Tensor):
            return ParamPair(
                mean=other @ self.mean,
                var=(other**2) @ self.var,
            )
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            return ParamPair(self.mean / other, self.var / (other**2))
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            return ParamPair(self.mean * other, self.var * (other**2))
        elif isinstance(other, ParamPair):
            return ParamPair(
                self.mean * other.mean,
                self.var * (other.var + other.mean**2) + (self.mean**2) * other.var,
            )
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __getitem__(self, index):
        return ParamPair(self.mean[index], self.var[index])

    @classmethod
    def cat(cls, tensors: list["ParamPair"], dim: int = 0) -> "ParamPair":
        return cls(
            mean=torch.cat([t.mean for t in tensors], dim=dim),
            var=torch.cat([t.var for t in tensors], dim=dim),
        )

    @classmethod
    def stack(cls, tensors: list["ParamPair"], dim: int = 0) -> "ParamPair":
        return cls(
            mean=torch.stack([t.mean for t in tensors], dim=dim),
            var=torch.stack([t.var for t in tensors], dim=dim),
        )

    @property
    def T(self):
        return ParamPair(self.mean.T, self.var.T)

    @property
    def device(self):
        if self.mean.device != self.var.device:
            raise ValueError(f"mean and var are on different devices: {self.mean.device} vs {self.var.device}")
        return self.mean.device


# Register ParamPair as a pytree node so torch.compile can treat it as a
# transparent two-tensor container rather than an opaque Python object.
# This allows the compiler to pass ParamPair across function boundaries in
# the FX graph and enables cross-layer kernel fusion.
torch.utils._pytree.register_pytree_node(
    ParamPair,
    lambda pp: ([pp.mean, pp.var], None),           # flatten
    lambda values, _: ParamPair(values[0], values[1]),  # unflatten
)


def sample_param_pair(input_dist: ParamPair, num_samples: int = 100) -> torch.Tensor:
    """
    Samples from a Gaussian distribution defined by ParamPair(mean, var).

    Args:
        input_dist: ParamPair with mean and var tensors.
        num_samples: Number of samples to draw.

    Returns:
        Tensor of shape [num_samples, ...] matching param.mean shape.
    """
    eps = torch.randn((num_samples,) + input_dist.mean.shape, device=input_dist.mean.device)
    input_dist = input_dist.unsqueeze(0)
    return input_dist.mean + eps * torch.sqrt(input_dist.var)


def calculate_dist_from_samples(samples: torch.Tensor) -> ParamPair:
    """
    Calculates the mean and variance of a distribution from samples.

    Args:
        samples: Tensor of shape [num_samples, ...] representing the samples.

    Returns:
        ParamPair with mean and variance calculated from the samples.
    """
    return torch.mean(samples, dim=0), torch.var(samples, dim=0, unbiased=True)

##########################
## Residual Connections ##
##########################

def residual(x: ParamPair, f: ParamPair, t1: float = 1, t2: float = 1) -> ParamPair:
    if config.residual_cov == 0.0:
        output = ParamPair(mean = x.mean + f.mean, var = t1 * x.var + t2 * f.var)
    else:
        # t1 and t2 are not applied together with the covariance term
        output = ParamPair(mean=x.mean + f.mean, var=x.var + f.var + 2 * config.residual_cov * torch.sqrt(x.var*f.var))

    return output


def chunked_over_batch(fn, x: ParamPair, chunk: int | None) -> ParamPair:
    """fn(x) for an elementwise moment map, evaluated `chunk` inputs of the batch at a time.

    The values are those of fn(x); the map's temporaries have the size of one chunk instead of the batch. Eager only:
    under torch.compile the whole batch runs at once (no extra memory, since Inductor fuses the map into one kernel)."""
    if not chunk or x.mean.shape[0] <= chunk or is_compiling():
        return fn(x)   # compiled: the fused kernels hold no temporaries, and an unrolled chunk loop costs compile time
    mean, var = torch.empty_like(x.mean), torch.empty_like(x.mean)
    for start in range(0, x.mean.shape[0], chunk):
        part = fn(ParamPair(x.mean[start:start + chunk], x.var[start:start + chunk]))
        mean[start:start + chunk], var[start:start + chunk] = part.mean, part.var
    return ParamPair(mean, var)
