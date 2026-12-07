"""Counter-based random numbers that are bit-identical on the CPU and on every CUDA GPU.

torch's CUDA generator gives other numbers on an L40S than on an A100 for one seed. Here element i of a draw
is a pure function of (seed, stream, kind, offset + i), whatever the device, the chunking or the shape.
The pipeline is Philox-4x32-10 (`philox`), then uniforms, then a float64 Box-Muller (`_box_muller`), then a cast.

- `normal` / `uniform`: N(0, 1) and U(0, 1) draws at an offset.
- `rows_normal`: per-row draws keyed by the row index (a readout's draws, whatever the batch).
- `CounterStream`: a sequential stream over them. `gamma` / `dirichlet`: Marsaglia-Tsang variates.

Usage: `z = normal((n, d), seed, offset, stream=STREAMS["predictive"])`. Tests: tests/sampling/test_counter_rng.py.
"""
import math

import torch

# one id per draw site of cvp.pipeline, so two sites seeded alike never share numbers
STREAMS = {"flat_sampler": 1, "predictive": 2, "student": 3, "ed_gauss": 4, "ed_dirichlet": 5, "fit": 6,
    "hybrid": 7, "hybrid_fit": 8, "hybrid_points": 9}
NORMAL, UNIFORM = 0, 1          # the counter's last word: normals and uniforms never share a Philox block
CHUNK_COUNTERS = 2 ** 20        # Philox blocks per pass (4 Mi values): bounds the int64 / float64 temporaries
GAMMA_TRIES = 16                # Marsaglia-Tsang tries per Gamma variate (acceptance >= 0.95 at alpha >= 1)

M32 = 0xFFFFFFFF
PHILOX_M = (0xD2511F53, 0xCD9E8D57)
PHILOX_W = (0x9E3779B9, 0xBB67AE85)
PHILOX_ROUNDS = 10
LN2_HI, LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10   # fdlibm's split: e * LN2_HI is exact
SQRT_HALF = math.sqrt(0.5)
HALF_PI = math.pi / 2
LOG_COEF = [1.0 / (2 * k + 1) for k in range(12)]                       # atanh series: log m = 2 s sum s^2k / (2k + 1)
SIN_COEF = [(-1) ** k / math.factorial(2 * k + 1) for k in range(10)]   # |phi| <= pi / 4: last term ~1e-19
COS_COEF = [(-1) ** k / math.factorial(2 * k) for k in range(11)]


def _mulhilo(a: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(high, low) 32 bits of a * m for a uint32 tensor (in int64) and a uint32 constant m, exactly in int64."""
    p_lo, p_hi = a * (m & 0xFFFF), a * (m >> 16)                 # a * m = p_hi 2^16 + p_lo, both < 2^48
    lo = (p_lo + ((p_hi & 0xFFFF) << 16)) & M32
    hi = (p_hi + (p_lo >> 16)) >> 16
    return hi, lo


def philox(c: list[torch.Tensor], key: tuple[int, int]) -> list[torch.Tensor]:
    """Philox-4x32-10 of the counter words c (4 int64 tensors in [0, 2^32)) under key (k0, k1): 4 int64 word tensors.

    The key is (seed bits 0-31, bits 32-63); the counter is ((offset + i) // 4 bits 0-31, bits 32-63, stream, kind).
    The uint32 arithmetic runs in int64 (`_mulhilo`), so every op is an exact integer op on every device.
    """
    k0, k1 = key
    for r in range(PHILOX_ROUNDS):
        if r:
            k0, k1 = (k0 + PHILOX_W[0]) & M32, (k1 + PHILOX_W[1]) & M32
        hi0, lo0 = _mulhilo(c[0], PHILOX_M[0])
        hi1, lo1 = _mulhilo(c[2], PHILOX_M[1])
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
    return c


def _poly(x: torch.Tensor, coef: list[float]) -> torch.Tensor:
    """sum coef[k] x^k by Horner, one op per kernel."""
    p = torch.full_like(x, coef[-1])
    for c in reversed(coef[:-1]):
        p = p * x
        p = p + c
    return p


def log(x: torch.Tensor) -> torch.Tensor:
    """Natural log of positive float64 values from + - * / only: x = m 2^e with m in [sqrt(1/2), sqrt(2)),
    log m = 2 atanh((m - 1) / (m + 1)) by its series (|s| <= 0.172, 12 terms: < 1e-17 relative)."""
    m, e = torch.frexp(x)
    low = m < SQRT_HALF
    m = torch.where(low, m * 2.0, m)
    e = (e - low.to(e.dtype)).double()
    s = (m - 1.0) / (m + 1.0)
    log_m = (s * _poly(s * s, LOG_COEF)) * 2.0
    return e * LN2_HI + (e * LN2_LO + log_m)


def cos_sin_2pi(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin)(2 pi u) of float64 u: the quadrant reduction on u itself (exact), Taylor on [-pi/4, pi/4]."""
    v = u * 4.0
    q = torch.round(v)
    phi = (v - q) * HALF_PI
    p2 = phi * phi
    s, c = phi * _poly(p2, SIN_COEF), _poly(p2, COS_COEF)
    q = q.long() % 4
    cos = torch.where(q == 0, c, torch.where(q == 1, -s, torch.where(q == 2, -c, s)))
    sin = torch.where(q == 0, s, torch.where(q == 1, c, torch.where(q == 2, -s, -c)))
    return cos, sin


def _to_uniform(w: torch.Tensor) -> torch.Tensor:
    return (w.double() + 0.5) * 2.0 ** -32


def _box_muller(w0: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two N(0, 1) values per word pair: sqrt(-2 log u0) (cos, sin)(2 pi u1), in float64.

    A float32 Box-Muller would show any difference between two libms. float64 pushes that error far below the
    float32 resolution. torch's float64 log / cos / sin still differ between CPU and CUDA in the last bit for some
    inputs, so `log` and `cos_sin_2pi` use only + - * / and sqrt, which IEEE 754 rounds correctly everywhere.
    Each torch op is its own kernel (no FMA contraction), and `_draw` is excluded from torch.compile for that reason.
    """
    r = torch.sqrt(log(_to_uniform(w0)) * -2.0)
    cos, sin = cos_sin_2pi(_to_uniform(w1))
    return r * cos, r * sin


def _values(a: int, b: int, seed: int, stream: int, kind: int, device) -> torch.Tensor:
    """The float64 values of Philox blocks a .. b - 1, 4 per block, in element order."""
    idx = torch.arange(a, b, device=device, dtype=torch.int64)
    c = [idx & M32, idx >> 32, torch.full_like(idx, stream), torch.full_like(idx, kind)]
    w = philox(c, (seed & M32, seed >> 32))
    if kind == UNIFORM:
        return torch.stack([_to_uniform(x) for x in w], -1).view(-1)
    z0, z1 = _box_muller(w[0], w[1])
    z2, z3 = _box_muller(w[2], w[3])
    return torch.stack([z0, z1, z2, z3], -1).view(-1)


@torch.compiler.disable
def _draw(shape, seed: int, offset: int, stream: int, kind: int, device, dtype, out) -> torch.Tensor:
    n = math.prod(shape)
    if not (0 <= seed < 2 ** 64 and 0 <= stream < 2 ** 32 and offset >= 0 and (offset + n + 3) // 4 < 2 ** 63):
        raise ValueError(f"seed {seed} (< 2^64), stream {stream} (< 2^32), offset {offset} (>= 0) out of range")
    if out is None:
        out = torch.empty(shape, device=device, dtype=dtype)
    elif out.numel() != n or not out.is_contiguous():
        raise ValueError(f"out: {tuple(out.shape)} (contiguous: {out.is_contiguous()}) does not hold {tuple(shape)}")
    flat, pos = out.view(-1), 0
    while pos < n:
        a = (offset + pos) // 4
        b = min(a + CHUNK_COUNTERS, (offset + n + 3) // 4)
        vals = _values(a, b, seed, stream, kind, out.device)
        lo = offset + pos - 4 * a
        take = min(n - pos, len(vals) - lo)
        flat[pos:pos + take].copy_(vals[lo:lo + take])
        pos += take
    return out


def normal(shape, seed: int, offset: int = 0, *, stream: int = 0, device=None, dtype=torch.float32,
        out: torch.Tensor | None = None) -> torch.Tensor:
    """N(0, 1) draws of `shape`; element i (row-major) is a pure function of (seed, stream, offset + i), so chunked or
    sharded draws equal one big draw. float32: bit-identical on every device; float64: the exact Box-Muller value."""
    return _draw(tuple(shape) if not isinstance(shape, int) else (shape,), seed, offset, stream, NORMAL, device, dtype,
        out)


def _normal_at(idx: torch.Tensor, seed: int, stream: int) -> torch.Tensor:
    """float64 N(0, 1) at the element positions idx (int64): the values normal() puts at those positions."""
    blk, lane = idx >> 2, idx & 3
    w = philox([blk & M32, blk >> 32, torch.full_like(idx, stream), torch.full_like(idx, NORMAL)],
        (seed & M32, seed >> 32))
    hi = lane >= 2
    r = torch.sqrt(log(_to_uniform(torch.where(hi, w[2], w[0]))) * -2.0)
    cos, sin = cos_sin_2pi(_to_uniform(torch.where(hi, w[3], w[1])))
    return torch.where((lane & 1) == 1, r * sin, r * cos)


@torch.compiler.disable
def rows_normal(row0: int, n_rows: int, draw0: int, n_draws: int, k: int, draws_per_row: int, seed: int, *,
        stream: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """[n_draws, n_rows, k] N(0, 1) draws of rows row0.. and draws draw0..: element (j, r, c) is the value of
    normal() at ((row0 + r) * draws_per_row + draw0 + j) * k + c. A row's draws thus depend only on its index, never
    on the batch, the draw chunk, the order or the device."""
    last = ((row0 + n_rows) * draws_per_row) * k
    if not (0 <= seed < 2 ** 64 and 0 <= stream < 2 ** 32 and min(row0, draw0) >= 0 and draw0 + n_draws <=
            draws_per_row and last // 4 < 2 ** 63):
        raise ValueError(f"rows_normal: seed {seed}, stream {stream}, rows {row0} + {n_rows}, draws {draw0} + "
            f"{n_draws} of {draws_per_row} out of range")
    out = torch.empty((n_draws, n_rows, k), device=device, dtype=dtype)
    flat, n = out.view(-1), out.numel()
    for a in range(0, n, 4 * CHUNK_COUNTERS):
        p = torch.arange(a, min(a + 4 * CHUNK_COUNTERS, n), device=out.device, dtype=torch.int64)
        j, r, c = p // (n_rows * k), (p // k) % n_rows, p % k
        flat[a:a + len(p)].copy_(_normal_at(((row0 + r) * draws_per_row + draw0 + j) * k + c, seed, stream))
    return out


def uniform(shape, seed: int, offset: int = 0, *, stream: int = 0, device=None) -> torch.Tensor:
    """U(0, 1) float64 draws (w + 0.5) 2^-32 of `shape`, element i a pure function of (seed, stream, offset + i)."""
    return _draw(tuple(shape) if not isinstance(shape, int) else (shape,), seed, offset, stream, UNIFORM, device,
        torch.float64, None)


class CounterStream:
    """A sequential stream over normal / uniform (how a seeded torch.Generator is used): each call takes the next
    numel elements, so the numbers depend on the calls' order and sizes, never on the device."""

    def __init__(self, seed: int, stream: int):
        self.seed, self.stream, self.offset = seed, stream, 0

    def normal(self, shape, device, dtype=torch.float32) -> torch.Tensor:
        out = normal(shape, self.seed, self.offset, stream=self.stream, device=device, dtype=dtype)
        self.offset += out.numel()
        return out


def gamma(alpha: torch.Tensor, cs: CounterStream, tries: int = GAMMA_TRIES) -> torch.Tensor:
    """Gamma(alpha, 1) of finite float64 alpha >= 1 (Marsaglia & Tsang 2000): try t of element i takes normal and
    uniform i + t numel past the stream's offset, the first accepted try wins, the stream moves on by tries x numel; an
    element without an accepted try raises (probability <= 0.05^tries)."""
    if alpha.dtype != torch.float64 or not bool((alpha >= 1).all()):
        raise ValueError("gamma: float64 alpha >= 1 only (the Proxy-EnD2 alpha = exp(z) + 1)")
    if not bool(torch.isfinite(alpha).all()):
        raise ValueError(f"gamma: {int((~torch.isfinite(alpha)).sum())} of {alpha.numel()} alpha values are not "
            "finite (a diverged Proxy-EnD2 student)")
    n, base = alpha.numel(), cs.offset
    cs.offset += tries * n
    d = alpha - 1.0 / 3.0
    c = torch.ones_like(d) / torch.sqrt(d * 9.0)
    out, done = torch.zeros_like(d), torch.zeros_like(d, dtype=torch.bool)
    for t in range(tries):
        x = normal(alpha.shape, cs.seed, base + t * n, stream=cs.stream, device=alpha.device, dtype=torch.float64)
        u = uniform(alpha.shape, cs.seed, base + t * n, stream=cs.stream, device=alpha.device)
        v = c * x
        v = v + 1.0
        v3 = (v * v) * v
        ok = (v > 0) & (log(u) < (x * x) * 0.5 + d * ((1.0 - v3) + log(v3)))
        out = torch.where(ok & ~done, d * v3, out)
        done = done | ok
        if bool(done.all()):
            return out
    raise RuntimeError(f"gamma: {int((~done).sum())} of {n} variates without an accepted try in {tries}")


def tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum over the last dim in a fixed pairwise order (keepdim): the same IEEE adds on every device."""
    while x.shape[-1] > 1:
        if x.shape[-1] % 2:
            x = torch.cat([x, torch.zeros_like(x[..., :1])], -1)
        x = x[..., 0::2] + x[..., 1::2]
    return x


def dirichlet(alpha: torch.Tensor, cs: CounterStream) -> torch.Tensor:
    """Dir(alpha) over the last dim of float64 alpha >= 1: normalised gamma variates, float64."""
    g = gamma(alpha, cs)
    return g / tree_sum(g)
