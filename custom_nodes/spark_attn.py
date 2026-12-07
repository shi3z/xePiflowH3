"""Spark-Attn-like sparse attention (Reblock + tile-mean top-k routing + Reweight), batched, for XPU. Quality study version.
Layout: q,k,v [1,H,L,D]; tokens [0:V0) = text/audio (exact sinks, dense query rows), [V0:L) = target video."""
import math, torch
import torch.nn.functional as F
T = 64

def _split_sizes(n):  # tiles -> (left, right)
    l = n // 2; return l, n - l

@torch.no_grad()
def reblock(kv, tile=T, iters=2):
    """kv [H,N,D] (N multiple of tile). Returns perm [H,N]: recursive balanced bisection on cosine distance in the key metric."""
    H, N, D = kv.shape; kvf = kv.float()
    M = torch.einsum("hnd,hne->hde", kvf, kvf) / N
    e, U = torch.linalg.eigh(M.cpu()); e = e.to(kv.device); U = U.to(kv.device)
    Wh = U @ torch.diag_embed(e.clamp(min=1e-6).sqrt()) @ U.transpose(1, 2)
    z = F.normalize(kvf @ Wh, dim=-1)
    groups = {N // tile: torch.arange(N, device=kv.device).expand(H, 1, N).contiguous()}   # ntiles -> idx [H,nseg,size]
    done = []
    while groups:
        new = {}
        for nt, idx in groups.items():
            if nt == 1: done.append(idx); continue
            Hh, S, n = idx.shape; lt, rt = _split_sizes(nt)
            zz = torch.gather(z.unsqueeze(1).expand(Hh, S, N, D), 2, idx.unsqueeze(-1).expand(Hh, S, n, D)) if S * n * D < 0 else z[torch.arange(Hh, device=z.device)[:, None, None], idx]
            a = zz[:, :, 0]; b = -a
            for _ in range(iters):
                s = (zz * F.normalize(a, dim=-1).unsqueeze(2)).sum(-1) - (zz * F.normalize(b, dim=-1).unsqueeze(2)).sum(-1)
                order = s.argsort(dim=-1, descending=True)
                P = order[..., : lt * tile]; Qo = order[..., lt * tile:]
                a = torch.gather(zz, 2, P.unsqueeze(-1).expand(-1, -1, -1, D)).mean(2)
                b = torch.gather(zz, 2, Qo.unsqueeze(-1).expand(-1, -1, -1, D)).mean(2)
            L_ = torch.gather(idx, 2, P); R_ = torch.gather(idx, 2, Qo)
            for t_, part in ((lt, L_), (rt, R_)):
                new[t_] = torch.cat([new[t_], part], 1) if t_ in new else part
        groups = new
    return torch.cat(done, 1).reshape(H, N)   # each done is [H,S,tile]; order irrelevant except tile contiguity

@torch.no_grad()
def spark_sdpa(q, k, v, V0, rho=0.2, dense_sdpa=None, hc=4, use_reblock=True, scale=None):
    _, H, L, D = q.shape; sc = scale or 1 / math.sqrt(D)
    nv = L - V0; nt = nv // T; vid = nt * T
    sink_idx = torch.cat([torch.arange(0, V0), torch.arange(V0 + vid, L)]).to(q.device); ns = sink_idx.numel()
    q0, k0, v0 = q[0], k[0], v[0]
    out = torch.empty_like(q0)
    kk = max(1, round(rho * nt))
    perm = (reblock(k0[:, V0:V0 + vid]) + V0) if use_reblock else (torch.arange(V0, V0 + vid, device=q.device) + 0).expand(H, vid)
    for h0 in range(0, H, hc):
        hs = slice(h0, min(H, h0 + hc)); hh = hs.stop - hs.start; ar = torch.arange(hs.start, hs.stop, device=q.device)[:, None]
        p = perm[hs]
        Kt = k0[ar, p].view(hh, nt, T, D); Vt = v0[ar, p].view(hh, nt, T, D); Qt = q0[ar, p].view(hh, nt, T, D)
        kbar = Kt.float().mean(2); R = torch.einsum("hid,hjd->hij", Qt.float().mean(2), kbar) * sc
        R = R + torch.diag_embed(torch.full((hh, nt), float("inf"), device=q.device))
        sel = R.topk(kk, dim=-1).indices                                     # [hh,nt,kk]
        keep = torch.zeros(hh, nt, nt, dtype=torch.bool, device=q.device); keep.scatter_(2, sel, True)
        qa = q0[hs, V0:V0 + vid].float().mean(1)                              # [hh,D]
        lg = torch.einsum("hjtd,hd->hjt", Kt.float(), qa) * sc
        w = torch.softmax(lg, -1).unsqueeze(-1)
        kt = (w * Kt.float()).sum(2); vt = (w * Vt.float()).sum(2)            # [hh,nt,D]
        beta = torch.logsumexp(lg, -1) - torch.einsum("hjd,hd->hj", kt, qa) * sc   # [hh,nt]
        sinkK = k0[hs][:, sink_idx]; sinkV = v0[hs][:, sink_idx]
        # gathered selected tiles per query tile
        Kg = Kt[torch.arange(hh, device=q.device)[:, None, None], sel].reshape(hh, nt, kk * T, D)
        Vg = Vt[torch.arange(hh, device=q.device)[:, None, None], sel].reshape(hh, nt, kk * T, D)
        Kall = torch.cat([sinkK.unsqueeze(1).expand(hh, nt, ns, D), Kg, kt.to(q.dtype).unsqueeze(1).expand(hh, nt, nt, D)], 2)
        Vall = torch.cat([sinkV.unsqueeze(1).expand(hh, nt, ns, D), Vg, vt.to(q.dtype).unsqueeze(1).expand(hh, nt, nt, D)], 2)
        bias = torch.zeros(hh, nt, 1, ns + kk * T + nt, device=q.device, dtype=torch.float32)
        sb = beta.unsqueeze(1).expand(hh, nt, nt).masked_fill(keep, -30000.0)
        bias[:, :, 0, ns + kk * T:] = sb
        o = F.scaled_dot_product_attention(Qt.reshape(hh * nt, 1, T, D).squeeze(1).view(hh * nt, T, D).unsqueeze(1) if False else Qt.reshape(hh * nt, 1, T, D),
                                           Kall.reshape(hh * nt, 1, -1, D), Vall.reshape(hh * nt, 1, -1, D),
                                           attn_mask=bias.reshape(hh * nt, 1, 1, -1).to(q.dtype), scale=sc)
        out[ar, p] = o.view(hh, nt, T, D).reshape(hh, vid, D)
    # exact rows for text/audio/remainder queries
    out[:, sink_idx] = dense_sdpa(q[:, :, sink_idx], k, v, scale=sc)[0]
    return out.unsqueeze(0)
