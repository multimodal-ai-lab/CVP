"""cvp.sampling.counter_rng: Philox against Random123's known answers and a pure-Python Philox, the float64 Box-Muller
against math's log / cos / sin, chunking invariance, N(0, 1) moments and KS, independence across seeds and streams,
Gamma / Dirichlet and FlatSampler's counter rng."""
import math

import numpy as np
import pytest
import torch
from scipy import stats
from torch import nn

from cvp.sampling import FlatSampler, counter_rng as CR

M32 = 0xFFFFFFFF
# Random123 kat_vectors: philox4x32 10 <counter x4> <key x2> -> <output x4>
KAT = [((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((M32,) * 4, (M32,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1))]
N_BIG = 1_000_000


def philox_ref(c: tuple, k: tuple) -> list[int]:
    """Philox-4x32-10 in Python integers (arbitrary precision: no emulation)."""
    c, (k0, k1) = list(c), k
    for r in range(10):
        if r:
            k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & M32, (p0 >> 32) ^ c[3] ^ k1, p0 & M32]
    return c


def normals_ref(seed: int, stream: int, n_blocks: int) -> list[float]:
    """The normals of blocks 0 .. n_blocks - 1: pure-Python Philox, Box-Muller with math.log / cos / sin."""
    out = []
    for j in range(n_blocks):
        w = philox_ref((j & M32, j >> 32, stream, CR.NORMAL), (seed & M32, seed >> 32))
        u = [(x + 0.5) * 2.0 ** -32 for x in w]
        for a, b in ((u[0], u[1]), (u[2], u[3])):
            r = math.sqrt(-2.0 * math.log(a))
            out += [r * math.cos(2 * math.pi * b), r * math.sin(2 * math.pi * b)]
    return out


@pytest.mark.parametrize("c, k, want", KAT)
def test_philox_known_answers(c, k, want):
    got = CR.philox([torch.tensor([x], dtype=torch.int64) for x in c], k)
    assert [int(g) for g in got] == list(want)
    assert philox_ref(c, k) == list(want)


def test_int64_emulation_equals_python_philox():
    g = np.random.default_rng(0)
    c = g.integers(0, 2 ** 32, size=(4, 512), dtype=np.uint64).astype(np.int64)
    c[:, :4] = [[0, M32, 1, 2 ** 31]] * 4          # the edges of the range
    for key in ((0, 0), (M32, M32), (12345, 2 ** 31 + 7)):
        got = torch.stack(CR.philox([torch.from_numpy(x) for x in c], key)).T.tolist()
        assert got == [philox_ref(tuple(int(v) for v in c[:, i]), key) for i in range(c.shape[1])]


@pytest.mark.parametrize("seed, stream", [(0, 0), (2 * 1_000_003 + 17, CR.STREAMS["flat_sampler"]), (2 ** 40 + 3, 9)])
def test_normals_equal_math_box_muller(seed, stream):
    """The float64 normals within 1e-13 of math's Box-Muller of the same words; the float32 casts agree."""
    want = torch.tensor(normals_ref(seed, stream, 128), dtype=torch.float64)
    got = CR.normal(512, seed, stream=stream, dtype=torch.float64)
    assert (got - want).abs().max().item() < 1e-13
    assert torch.equal(CR.normal(512, seed, stream=stream), want.float())


def test_log_cos_sin_accuracy():
    u = CR.uniform(N_BIG, 3)
    assert ((CR.log(u) - torch.log(u)).abs() / torch.log(u).abs()).max().item() < 4e-16
    x = torch.exp(torch.linspace(-700, 700, 10_001, dtype=torch.float64))
    assert ((CR.log(x) - torch.log(x)).abs() / torch.log(x).abs().clamp_min(1e-300)).max().item() < 4e-16
    c, s = CR.cos_sin_2pi(u)
    assert (c - torch.cos(2 * math.pi * u)).abs().max().item() < 1e-15
    assert (s - torch.sin(2 * math.pi * u)).abs().max().item() < 1e-15


def test_chunking_invariance(monkeypatch):
    one = CR.normal(10_007, 5, 3)
    assert torch.equal(torch.cat([CR.normal(4001, 5, 3), CR.normal(6006, 5, 3 + 4001)]), one)
    assert torch.equal(torch.cat([CR.normal(1, 5, 3 + k) for k in range(37)]), one[:37])
    assert torch.equal(CR.normal((7, 11, 13), 5, 3).view(-1), one[:1001])
    monkeypatch.setattr(CR, "CHUNK_COUNTERS", 3)       # many passes, unaligned at both ends
    assert torch.equal(CR.normal(10_007, 5, 3), one)
    out = torch.empty(10_007)
    assert CR.normal(10_007, 5, 3, out=out) is out and torch.equal(out, one)


def test_rows_normal_is_normal_at_the_row_positions(monkeypatch):
    """Element (j, r, c) of rows_normal is normal()'s element ((row0 + r) * per_row + draw0 + j) * k + c."""
    rows, per_row, k = 13, 50, 7
    full = CR.normal(rows * per_row * k, 9, stream=2, dtype=torch.float64).view(rows, per_row, k)
    want = full[3:9, 10:35].permute(1, 0, 2)
    assert torch.equal(CR.rows_normal(3, 6, 10, 25, k, per_row, 9, stream=2, dtype=torch.float64), want)
    monkeypatch.setattr(CR, "CHUNK_COUNTERS", 3)       # many passes
    assert torch.equal(CR.rows_normal(3, 6, 10, 25, k, per_row, 9, stream=2), want.float())
    with pytest.raises(ValueError):
        CR.rows_normal(0, 1, 40, 20, k, per_row, 9, stream=2)   # draws past the row's block


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_and_cuda_draw_the_same_numbers():
    """normal and rows_normal are bit-identical on the CPU and on the GPU; a counter FlatSampler draw (mean + std *
    the same normals) agrees to float32 rounding, since the two devices round sqrt and the fused multiply-add apart."""
    gpu = torch.device("cuda")
    assert torch.equal(CR.normal(100_003, 7, 5, stream=2), CR.normal(100_003, 7, 5, stream=2, device=gpu).cpu())
    args = (3, 17, 10, 40, 9, 100, 7)
    assert torch.equal(CR.rows_normal(*args, stream=2), CR.rows_normal(*args, stream=2, device=gpu).cpu())
    got = []
    for dev in (torch.device("cpu"), gpu):
        net, var = _model()
        net = net.to(dev)
        sampler = FlatSampler.from_named_variances(net, {n: v.to(dev) for n, v in var.items()}, dev, rng="counter")
        sampler.seed(1_000_003 + 4)
        with sampler.draw():
            got.append(torch.cat([p.detach().flatten().cpu() for p in net.parameters()]))
    assert torch.allclose(*got, rtol=1e-6, atol=1e-7)


def test_counter_stream_is_one_draw():
    cs = CR.CounterStream(4, 2)
    parts = [cs.normal(n, "cpu") for n in (5, 1, 300, 7)]
    assert torch.equal(torch.cat(parts), CR.normal(313, 4, stream=2)) and cs.offset == 313


def test_moments_and_ks():
    x = CR.normal(N_BIG, 11, dtype=torch.float64).numpy()
    se = 1 / math.sqrt(N_BIG)
    assert abs(x.mean()) < 5 * se and abs(x.var() - 1) < 5 * math.sqrt(2) * se
    assert abs(stats.skew(x)) < 5 * math.sqrt(6) * se and abs(stats.kurtosis(x)) < 5 * math.sqrt(24) * se
    assert stats.kstest(x, "norm").pvalue > 1e-3
    u = CR.uniform(N_BIG, 11).numpy()
    assert stats.kstest(u, "uniform").pvalue > 1e-3 and 0 < u.min() and u.max() < 1


def test_uncorrelated_across_seeds_streams_lags():
    bound = 5 / math.sqrt(N_BIG)
    a = CR.normal(N_BIG, 100, dtype=torch.float64)
    for b in (CR.normal(N_BIG, 101, dtype=torch.float64), CR.normal(N_BIG, 100, stream=1, dtype=torch.float64),
            CR.normal(N_BIG, 100 + 2 ** 32, dtype=torch.float64), a.roll(1), a.roll(2), a.roll(4)):
        assert abs(torch.corrcoef(torch.stack([a, b]))[0, 1].item()) < bound
    # the Box-Muller pair (cos, sin) of one radius: uncorrelated, and so are their squares' deviations
    pairs = a.view(-1, 2)
    assert abs(torch.corrcoef(pairs.T)[0, 1].item()) < 2 * bound


@pytest.mark.parametrize("alpha", [1.0, 1.5, 10.0, 1000.0])
def test_gamma(alpha):
    g = CR.gamma(torch.full((200_000,), alpha, dtype=torch.float64), CR.CounterStream(1, 5)).numpy()
    assert stats.kstest(g, "gamma", args=(alpha,)).pvalue > 1e-3


def test_gamma_rejects_infinite_alpha():
    with pytest.raises(ValueError, match="not finite"):
        CR.gamma(torch.tensor([2.0, math.inf], dtype=torch.float64), CR.CounterStream(1, 5))


def test_dirichlet():
    alpha = torch.tensor([1.0, 2.0, 5.0, 1.0, 30.0], dtype=torch.float64).expand(100_000, -1).contiguous()
    cs = CR.CounterStream(2, 5)
    d = CR.dirichlet(alpha, cs)
    assert cs.offset == CR.GAMMA_TRIES * alpha.numel()
    assert (d.sum(-1) - 1).abs().max().item() < 1e-15
    a0 = alpha[0].sum()
    assert ((d.mean(0) - alpha[0] / a0).abs() < 5 * (alpha[0] * (a0 - alpha[0]) / a0 ** 2 / (a0 + 1) / 1e5).sqrt()).all()
    assert torch.equal(CR.dirichlet(alpha, CR.CounterStream(2, 5)), d)


def test_tree_sum():
    x = torch.rand(9, 13, dtype=torch.float64)
    assert torch.allclose(CR.tree_sum(x)[:, 0], x.sum(-1), rtol=1e-15, atol=0)


def _model() -> tuple[nn.Module, dict]:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(7, 5), nn.Linear(5, 3))
    return net, {n: torch.rand_like(p) for n, p in net.named_parameters()}


def test_flat_sampler_counter():
    net, var = _model()
    mean = torch.cat([p.detach().flatten() for p in net.parameters()])
    sampler = FlatSampler.from_named_variances(net, var, torch.device("cpu"), rng="counter")
    with pytest.raises(RuntimeError):
        sampler.sample()
    sampler.seed(1_000_003 + 4)
    n = mean.numel()
    for k in range(3):
        with sampler.draw():
            got = torch.cat([p.detach().flatten() for p in net.parameters()])
        eps = CR.normal(n, 1_000_003 + 4, k * n, stream=CR.STREAMS["flat_sampler"])
        assert torch.equal(got, mean + eps * sampler.sigma)
    assert torch.equal(torch.cat([p.detach().flatten() for p in net.parameters()]), mean)
    sampler.seed(1_000_003 + 4)                       # a re-seed restarts the draw count
    with sampler.draw():
        again = torch.cat([p.detach().flatten() for p in net.parameters()])
    assert torch.equal(again, mean + CR.normal(n, 1_000_003 + 4, stream=1) * sampler.sigma)


def test_flat_sampler_torch_default_unchanged():
    net, var = _model()
    mean = torch.cat([p.detach().flatten() for p in net.parameters()])
    sampler = FlatSampler.from_named_variances(net, var, torch.device("cpu"))
    assert sampler.rng == "torch"
    with pytest.raises(RuntimeError):
        sampler.seed(0)
    torch.manual_seed(42)
    with sampler.draw():
        got = torch.cat([p.detach().flatten() for p in net.parameters()])
    torch.manual_seed(42)
    assert torch.equal(got, mean + torch.empty_like(mean).normal_() * sampler.sigma)
