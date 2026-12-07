"""attention.fused_value_only: value-only attention from two fused kernels equals the explicit A mu_V, (A * A) Var_V."""
import pytest
import torch
import torch.nn.functional as F

from cvp.models.cvp.attention import fused_value_only

TOL = {torch.float64: 1e-12, torch.float32: 2e-6}   # largest difference relative to the largest value


def explicit(Q, K, Vm, Vv, scale, mask):
    s = Q @ K.transpose(-2, -1) * scale
    A = F.softmax(s if mask is None else s + mask, dim=-1)
    return A @ Vm, (A * A) @ Vv


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def masks(B, h, n, dtype):
    keep = torch.zeros(B, 1, n, n, dtype=dtype)
    pad_inf = keep.clone()
    pad_inf[0, :, :, -3:] = float("-inf")             # padded keys of the first input (ViLT's text padding)
    pad_big = keep.clone()
    pad_big[1, :, :, -5:] = -1e4                        # HF's large-negative convention
    key_only = torch.zeros(B, 1, 1, n, dtype=dtype)     # broadcast over the queries
    key_only[0, ..., -2:] = float("-inf")
    return {"none": None, "inf": pad_inf, "large_negative": pad_big, "key_only": key_only}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mask_kind", ["none", "inf", "large_negative", "key_only"])
def test_fused_matches_explicit_4d(dtype, mask_kind):
    torch.manual_seed(0)
    B, h, n, d = 2, 3, 19, 8
    Q, K, Vm = (torch.randn(B, h, n, d, dtype=dtype) for _ in range(3))
    Vv = torch.rand(B, h, n, d, dtype=dtype)
    mask = masks(B, h, n, dtype)[mask_kind]
    m, v = fused_value_only(Q, K, Vm, Vv, d ** -0.5, mask)
    m0, v0 = explicit(Q, K, Vm, Vv, d ** -0.5, mask)
    assert rel(m, m0) < TOL[dtype] and rel(v, v0) < TOL[dtype]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fused_matches_explicit_3d_layout(dtype):
    """BEiT-3's (B*h, n, d) layout with a per-(batch*head) mask."""
    torch.manual_seed(1)
    Bh, n, d = 6, 13, 8
    Q, K, Vm = (torch.randn(Bh, n, d, dtype=dtype) for _ in range(3))
    Vv = torch.rand(Bh, n, d, dtype=dtype)
    mask = torch.zeros(Bh, n, n, dtype=dtype)
    mask[:2, :, -4:] = float("-inf")
    m, v = fused_value_only(Q, K, Vm, Vv, 1.0, mask)
    m0, v0 = explicit(Q, K, Vm, Vv, 1.0, mask)
    assert m.shape == m0.shape and v.shape == v0.shape
    assert rel(m, m0) < TOL[dtype] and rel(v, v0) < TOL[dtype]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernel")
@pytest.mark.parametrize("mask_kind", ["none", "inf", "large_negative", "key_only"])
def test_fused_cuda_float32(mask_kind):
    torch.manual_seed(2)
    B, h, n, d = 2, 3, 21, 16
    dev = torch.device("cuda")
    Q, K, Vm = (torch.randn(B, h, n, d, device=dev) for _ in range(3))
    Vv = torch.rand(B, h, n, d, device=dev)
    mask = masks(B, h, n, torch.float32)[mask_kind]
    mask = None if mask is None else mask.to(dev)
    m, v = fused_value_only(Q, K, Vm, Vv, d ** -0.5, mask)
    m0, v0 = explicit(Q.double(), K.double(), Vm.double(), Vv.double(), d ** -0.5,
        None if mask is None else mask.double())
    assert rel(m.double(), m0) < 1e-5 and rel(v.double(), v0) < 1e-5
