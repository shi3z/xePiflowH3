#!/usr/bin/env python3
"""Spark-Attn-like (Reblock + top-k tile routing + Reweight) vs fixed-raster tiles, on REAL captured q/k/v, same keep ratio.
Per Spark-H3 tech report (arXiv 2611.24256) as summarised from its README: 64-token tiles from recursive binary split on cosine distance
under key metric M=K^T K/N; tile-mean router; text/audio exact sinks; Reweight with per-head anchor (mean video query):
 w_J=softmax(K_J qbar*s), k~=sum w K, v~=sum w V, beta=log sum exp(K_J qbar*s) - s(qbar,k~); dropped tile logit = s(q,k~)+beta.
usage: eval_spark.py QKV_DIR FILE.pt rho [rho...]"""
import json, math, os, sys, torch
root, fname = sys.argv[1], sys.argv[2]; rhos = [float(x) for x in sys.argv[3:]] or [0.1, 0.2]
meta = json.load(open(os.path.join(root, "meta.json"))); V0 = next(s[0] for s in meta["segments"] if s[2] == "video")
dev = "xpu"; T = 64
d = torch.load(os.path.join(root, fname)); q, k, v = (d[x][0].to(dev).float() for x in "qkv"); H, L, D = q.shape; sc = 1 / math.sqrt(D)

def reblock(kv_, tile=T, iters=2):
    """kv_: [N,D] keys of one head-group -> permutation (len multiple of tile) via recursive balanced 2-split."""
    N = kv_.shape[0]; M = kv_.T @ kv_ / N
    e, U = torch.linalg.eigh(M); Wh = U @ torch.diag(e.clamp(min=1e-6).sqrt()) @ U.T
    z = torch.nn.functional.normalize(kv_ @ Wh, dim=-1)
    out = []
    def rec(idx):
        if idx.numel() <= tile: out.append(idx); return
        zz = z[idx]; a = zz[0]; b = -zz[0]
        for _ in range(iters):
            s = zz @ (torch.nn.functional.normalize(a, dim=0)) - zz @ (torch.nn.functional.normalize(b, dim=0))
            order = s.argsort(descending=True); half = (idx.numel() // (2 * tile)) * tile or tile
            P = order[:half]; Q_ = order[half:]; a = zz[P].mean(0); b = zz[Q_].mean(0)
        rec(idx[P]); rec(idx[Q_])
    rec(torch.arange(N, device=dev)); return torch.cat(out)
g = torch.Generator(device=dev); g.manual_seed(0)

nv = L - V0; ntile = nv // T; vid = ntile * T; rem = nv - vid       # remainder video tokens -> exact sinks
sink = torch.cat([torch.arange(0, V0), torch.arange(V0 + vid, L)]).to(dev)
def run(mode, rho):
    out = torch.empty_like(q)
    for h in range(H):
        Q, K, Vv = q[h], k[h], v[h]
        if mode == "reblock":   # permutation from this head's keys (Spark computes it once from keys; per-head here = upper bound of grouping quality)
            perm = reblock(K[V0:V0 + vid]) + V0
        else:
            perm = torch.arange(V0, V0 + vid, device=dev)
        Kt = K[perm].view(ntile, T, D); Vt = Vv[perm].view(ntile, T, D); Qt = Q[perm].view(ntile, T, D)
        kbar = Kt.mean(1); qbar_t = Qt.mean(1)
        R = qbar_t @ kbar.T * sc; kk = max(1, round(rho * ntile))
        keep = torch.zeros(ntile, ntile, dtype=torch.bool, device=dev); keep.scatter_(1, R.topk(kk, dim=1).indices, True)
        keep |= torch.eye(ntile, dtype=torch.bool, device=dev)
        # reweight terms
        qa = Q[V0:V0 + vid].mean(0)
        lg = (Kt @ qa) * sc; w = torch.softmax(lg, 1).unsqueeze(-1)
        kt = (w * Kt).sum(1); vt = (w * Vt).sum(1); logm = torch.logsumexp(lg, 1)
        beta = logm - (kt @ qa) * sc
        sinkK, sinkV = K[sink], Vv[sink]
        Kf = Kt.reshape(-1, D); Vf = Vt.reshape(-1, D)
        for i in range(ntile):
            ke = keep[i]; tok = ke.repeat_interleave(T)
            S = torch.cat([(Qt[i] @ sinkK.T) * sc, ((Qt[i] @ Kf.T) * sc).masked_fill(~tok, -float("inf"))], 1)
            Sp = ((Qt[i] @ kt.T) * sc + beta).masked_fill(ke.unsqueeze(0), -float("inf"))
            A = torch.softmax(torch.cat([S, Sp], 1), 1); ns = sinkK.shape[0]
            o = A[:, :ns] @ sinkV + A[:, ns:ns + Kf.shape[0]] @ Vf + A[:, ns + Kf.shape[0]:] @ vt
            out[h, perm[i * T:(i + 1) * T]] = o
        # non-video query rows (text/audio/remainder): dense
        rows = sink
        out[h, rows] = torch.softmax((Q[rows] @ K.T) * sc, 1) @ Vv
    return out
ref = torch.empty_like(q)
for h in range(H): ref[h] = torch.softmax((q[h] @ k[h].T) * sc, 1) @ v[h]
for rho in rhos:
    for mode in ("raster", "reblock"):
        o = run(mode, rho); vid_sl = slice(V0, L)
        rel = ((o - ref)[:, vid_sl].flatten(1).norm(dim=1) / ref[:, vid_sl].flatten(1).norm(dim=1))
        print(f"{fname} rho={rho:.2f} {mode:8s} (T=64, reweight)  relL2 mean {rel.mean():.4f} worst {rel.max():.4f}", flush=True)
