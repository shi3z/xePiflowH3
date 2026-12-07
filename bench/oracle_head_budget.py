#!/usr/bin/env python3
"""Upper bound on lossless-ish sparsity: for every head pick the smallest top-k fraction f (B=128, with summary term) whose attention-output
relative L2 error vs dense is <= TARGET, else keep all (f=1). Reports the mean kept fraction over heads = the best attention speed-up a
head-adaptive block-sparse scheme could reach at that error (ignoring gather/kernel overhead).
usage: oracle_head_budget.py QKV_DIR FILE.pt [TARGET=0.05]"""
import math, os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_sparse_offline import sparse_attn

root, fname = sys.argv[1], sys.argv[2]; target = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
meta = json.load(open(os.path.join(root, "meta.json"))); text_len = next(s[1] - s[0] for s in meta["segments"] if s[2] == "text")
d = torch.load(os.path.join(root, fname)); dev = "xpu"
q, k, v = (d[x][0].to(dev).float() for x in "qkv"); scale = 1 / math.sqrt(q.shape[-1])
ref, _ = sparse_attn(q, k, v, "dense", {"B": 256}, text_len, scale)
grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]
H = q.shape[0]; best = torch.ones(H); errs = {}
for f in grid:
    o, frac = sparse_attn(q, k, v, "topk", {"B": 128, "f": f, "pool": 1}, text_len, scale)
    rel = ((o - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).cpu(); errs[f] = rel
    ok = (rel <= target) & (best == 1.0); best[ok] = frac if False else f
mean_keep = best.mean().item()
print(f"{fname} target relL2<={target}: mean per-head keep {mean_keep*100:.0f}%  -> attention speed-up bound {1/mean_keep:.2f}x")
print(f"heads needing >=70% keep (or dense): {(best >= 0.7).sum().item()}/{H} ; heads fine at <=20% keep: {(best <= 0.2).sum().item()}")
for f in (0.2, 0.5): print(f"  f={f}: heads with err<={target}: {(errs[f] <= target).sum().item()}/{H}")
