import torch, triton, triton.language as tl, math

@triton.jit
def _fa_fwd(Q, K, V, O, sq_h, sq_l, sk_h, sk_l, sv_h, sv_l, so_h, so_l, L, qk_scale,
            BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0); h = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rd = tl.arange(0, D); rn = tl.arange(0, BN)
    q = tl.load(Q + h * sq_h + rm[:, None] * sq_l + rd[None, :], mask=rm[:, None] < L, other=0.0)
    q = (q * qk_scale).to(q.dtype)
    m_i = tl.full([BM], -float("inf"), tl.float32); l_i = tl.zeros([BM], tl.float32); acc = tl.zeros([BM, D], tl.float32)
    for n in range(0, L, BN):
        cn = n + rn
        k = tl.load(K + h * sk_h + cn[None, :] * sk_l + rd[:, None], mask=cn[None, :] < L, other=0.0)
        s = tl.dot(q, k)
        if n + BN > L:
            s = tl.where((n + tl.arange(0, BN))[None, :] < L, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None]); alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + h * sv_h + cn[:, None] * sv_l + rd[None, :], mask=cn[:, None] < L, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + h * so_h + rm[:, None] * so_l + rd[None, :], acc.to(O.dtype.element_ty), mask=rm[:, None] < L)

def fa(q, k, v, BM=128, BN=64, warps=8, stages=2):
    # q,k,v: [1,H,L,D] (any strides in L, contiguous D)
    B, H, L, D = q.shape; o = torch.empty_like(q)
    grid = (triton.cdiv(L, BM), H)
    _fa_fwd[grid](q, k, v, o, q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2), o.stride(1), o.stride(2),
                  L, (1.0 / math.sqrt(D)) * 1.4426950408889634, BM=BM, BN=BN, D=D, num_warps=warps, num_stages=stages)
    return o
