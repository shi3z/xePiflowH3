"""Numerically faithful torch emulation of the Xe2 fully-INT8 FlashAttention kernel (xfa/fa_dense.cpp, FAJ): used for video-level quality gates.
Same arithmetic: per-row symmetric int8 Q,K; V int8 with static per-head per-dim scale; QK s8xs8->s32 (exact in fp32); online softmax over 32-key blocks
with lazy rescale (l and s32 O rescaled only when a row max grows); P = exp2(S-m) <= 1 quantised to u8 with scale 255 and a deterministic low-discrepancy
dither  u = frac(frac(i*0.618034) + kb*0.381966), i = row%8*16 + key%16;  O accumulated as integers (held in fp32, products < 2^24 per block)."""
import math, torch
PHI1, PHI2 = 0.6180339887, 0.381966011

def _rowq(x):
    s = (x.abs().amax(-1, keepdim=True) / 127)
    s = torch.where(s == 0, torch.ones_like(s), s)
    return torch.round(x / s).clamp_(-127, 127), s

@torch.no_grad()
def int8_attn(q, k, v, hc=14, bk=32, pv8=True):
    """q,k,v [1,H,L,D] (bf16/fp16/fp32) -> [1,H,L,D] in q.dtype"""
    _, H, L, D = q.shape; dev = q.device; c = 1.0 / math.sqrt(D) * 1.4426950408889634
    out = torch.empty_like(q)
    idx = torch.arange(128, device=dev, dtype=torch.float32) * PHI1; dith = (idx - idx.floor()).view(8, 16)
    dith32 = torch.cat([dith, dith], 1)                                   # [8,32]
    for h0 in range(0, H, hc):
        hs = slice(h0, min(H, h0 + hc)); hh = hs.stop - hs.start
        qf, kf, vf = q[0, hs].float(), k[0, hs].float(), v[0, hs].float()
        q8, sq = _rowq(qf); k8, sk = _rowq(kf); sq = sq * c
        sv = (vf.abs().amax(1, keepdim=True) / 127).clamp_(min=1e-12); v8 = torch.round(vf / sv).clamp_(-127, 127)
        vfull = vf if not pv8 else None
        del qf, kf
        m = torch.full((hh, L, 1), -float("inf"), device=dev); l = torch.zeros(hh, L, 1, device=dev); O = torch.zeros(hh, L, D, device=dev)
        ddrow = dith32.repeat(math.ceil(L / 8), 1)[:L].unsqueeze(0)       # [1,L,32] row r uses dith32[r%8]
        k8t = k8.transpose(1, 2).contiguous(); skt = sk.transpose(1, 2).contiguous()
        for kb in range(0, L, bk):
            e = min(L, kb + bk); n = e - kb
            S = (q8 @ k8t[:, :, kb:e]) * sq * skt[:, :, kb:e]
            mn = torch.maximum(m, S.amax(-1, keepdim=True))
            grew = mn > m
            if bool(grew.any()):
                a = torch.exp2(m - mn); a = torch.where(torch.isinf(m), torch.zeros_like(a), a)
                a = torch.where(grew, a, torch.ones_like(a))
                l = l * a; O = torch.round(O * a); m = mn
            P = torch.exp2(S - m)
            l += P.sum(-1, keepdim=True)
            if pv8:
                dd = ddrow[:, :, :n] + float(kb // bk) * PHI2
                dd = dd - dd.floor()
                p8 = torch.round(P * 255 - 0.5 + dd).clamp_(0, 255)
                O += p8 @ v8[:, kb:e]
            else:
                O += P @ vfull[:, kb:e] * 255
        out[0, hs] = (O / (l * 255) * sv).to(q.dtype)
    return out
