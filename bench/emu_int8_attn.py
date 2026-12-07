#!/usr/bin/env python3
"""Emulate the INT8 attention numerics of the Xe2 kernel on REAL captured q/k/v and report output error vs fp32 dense.
Schemes (all with the kernel's online softmax over 32-key blocks):
  qk8      : Q,K per-row symmetric int8 (QK^T exact int32 accumulate), P/V in fp32
  qk8_pv8  : + P quantised to uint8 with fixed scale 255 relative to the running row max, V per-channel int8 (static per head), int32 accumulate
  variants: 'rnd' round-to-nearest, 'stoch' stochastic rounding of P, 'ksmooth' K mean-subtraction before quantisation (softmax-invariant)
usage: emu_int8_attn.py QKV_DIR FILE.pt"""
import math, os, sys, torch
dev = "xpu"; BK = 32
d = torch.load(os.path.join(sys.argv[1], sys.argv[2])); q, k, v = (d[x][0].to(dev).float() for x in "qkv"); H, L, D = q.shape
sc = 1 / math.sqrt(D) * 1.4426950408889634
ref = torch.empty_like(q)
for h in range(H): ref[h] = torch.softmax((q[h] @ k[h].T) * sc * 0.6931471805599453, 1) @ v[h]
def rowq(x):
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127; return torch.round(x / s).clamp(-127, 127), s
def run(ksmooth, pv8, stoch):
    kk = k - k.mean(1, keepdim=True) if ksmooth else k
    q8, sq = rowq(q); k8, sk = rowq(kk)
    S_all = None
    if pv8:
        sv = v.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127; v8 = torch.round(v / sv).clamp(-127, 127)
    out = torch.empty_like(q)
    for h0 in range(0, H, 8):
        hs = slice(h0, h0 + 8); hh = hs.stop - hs.start
        m = torch.full((hh, L, 1), -1e30, device=dev); l = torch.zeros(hh, L, 1, device=dev); O = torch.zeros(hh, L, D, device=dev)
        for kb in range(0, L, BK):
            ks = slice(kb, min(L, kb + BK))
            S = (q8[hs] @ k8[hs][:, ks].transpose(1, 2)) * sq[hs] * sk[hs][:, ks].transpose(1, 2) * sc   # int8*int8 exact in fp32 (< 2^24)
            mn = torch.maximum(m, S.amax(-1, keepdim=True)); alpha = torch.exp2(m - mn); m = mn
            P = torch.exp2(S - m)
            l = l * alpha + P.sum(-1, keepdim=True)
            if pv8:
                x = P * 255
                p8 = torch.floor(x + torch.rand_like(x)) if stoch else torch.round(x)
                O = O * alpha + (p8 @ v8[hs][:, ks]) / 255 * sv[hs]
            else:
                O = O * alpha + P @ v[hs][:, ks]
        out[hs] = O / l
    return out
def rep(name, o):
    rel = (o - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    cos = torch.nn.functional.cosine_similarity(o.reshape(-1, D), ref.reshape(-1, D), dim=-1)
    print(f"{sys.argv[2]:10s} {name:28s} relL2 mean {rel.mean():.4f} worst {rel.max():.4f}  cos mean {cos.mean():.5f} min {cos.min():.4f}", flush=True)
rep("qk8 (pv fp32)", run(False, False, False))
rep("qk8 + ksmooth", run(True, False, False))
rep("qk8 + pv8 (u8 round)", run(True, True, False))
rep("qk8 + pv8 (u8 stochastic)", run(True, True, True))
