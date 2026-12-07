"""Fused INT8 ConvRot linear for Intel XPU (torch._int_mm + Triton fused quant / epilogue)."""
import torch, triton, triton.language as tl

@triton.jit
def _quant_rows(x_ptr, q_ptr, s_ptr, K, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(0, K, BLOCK):
        m = (k + offs) < K
        v = tl.load(x_ptr + r * K + k + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(v))
    s = tl.maximum(tl.max(amax, axis=0) / 127.0, 1e-30)
    inv = 1.0 / s
    for k in range(0, K, BLOCK):
        m = (k + offs) < K
        v = tl.load(x_ptr + r * K + k + offs, mask=m, other=0.0).to(tl.float32)
        q = tl.extra.intel.libdevice.rint(v * inv) if False else tl.math.floor(v * inv + 0.5)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(q_ptr + r * K + k + offs, q.to(tl.int8), mask=m)
    tl.store(s_ptr + r, s)

@triton.jit
def _epilogue(acc_ptr, xs_ptr, ws_ptr, b_ptr, o_ptr, N, HAS_B: tl.constexpr, W_PER_CH: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    xs = tl.load(xs_ptr + r)
    offs = tl.arange(0, BLOCK)
    for n in range(0, N, BLOCK):
        m = (n + offs) < N
        a = tl.load(acc_ptr + r * N + n + offs, mask=m, other=0).to(tl.float32)
        if W_PER_CH:
            ws = tl.load(ws_ptr + n + offs, mask=m, other=0.0)
        else:
            ws = tl.load(ws_ptr)
        o = a * (xs * ws)
        if HAS_B:
            o = o + tl.load(b_ptr + n + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(o_ptr + r * N + n + offs, o.to(o_ptr.dtype.element_ty), mask=m)

from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
import os
CHUNK_BYTES = int(os.environ.get("INT8_CHUNK_MB", 768)) * 2**20
_H = {}
def hadamard(g, device, dtype):
    k = (g, device, dtype)
    if k not in _H:
        _H[k] = _build_hadamard(g, device=device, dtype=dtype)
    return _H[k]

_WT = {}
def weight_t(w):
    k = (w.data_ptr(), tuple(w.shape))
    t = _WT.get(k)
    if t is None:
        t = w.t().contiguous(); _WT[k] = t
    return t

def int8_linear_fast(x, weight, weight_scale, bias, out_dtype, convrot, group, hmat=None, cache_wt=True):
    shp = x.shape; K = shp[-1]; x2 = x.reshape(-1, K)
    if convrot:
        h = hmat if hmat is not None else hadamard(group, x.device, x.dtype)
        x2 = torch.matmul(x2.reshape(-1, K // group, group), h).reshape(-1, K)
    M = x2.shape[0]; N = weight.shape[0]
    ws = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    wt = weight.t()  # transposed view: no copy, no extra VRAM
    rows = max(256, (CHUNK_BYTES // (N * 4)) // 256 * 256)  # cap the int32 accumulator
    b = bias if bias is not None else ws
    for r0 in range(0, M, rows):
        xc = x2[r0:r0 + rows]; m = xc.shape[0]
        q = torch.empty((m, K), dtype=torch.int8, device=x.device); s = torch.empty(m, dtype=torch.float32, device=x.device)
        _quant_rows[(m,)](xc, q, s, K, BLOCK=2048)
        acc = torch._int_mm(q, wt)
        _epilogue[(m,)](acc, s, ws, b, out[r0:r0 + rows], N, HAS_B=bias is not None, W_PER_CH=ws.numel() > 1, BLOCK=2048)
    return out.reshape(*shp[:-1], N)
