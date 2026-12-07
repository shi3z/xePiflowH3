#!/usr/bin/env python3
"""Offline quality study of sparse-attention patterns on REAL pi-H3 q/k/v (captured with custom_nodes/capture_qkv.py).

For each capture file and each candidate pattern, emulate the sparse attention EXACTLY (masked softmax, not a fast kernel) and
report the output error against dense attention, plus the kept fraction of key tokens. No video generation is needed, so patterns
can be compared in minutes using a few GiB of VRAM.

  python eval_sparse_offline.py QKV_DIR 'topk:B=128,f=0.2' 'thr:B=64,tau=1.0' 'topk:B=128,f=0.2,pool=1' ...

Pattern grammar  name:key=val,...
  topk  : per (head, query block) keep the top f*nk key blocks by pooled q.k score (diagonal block always kept)
  thr   : per (head, query block) keep key blocks whose pooled score >= mean + tau*std of that row (Sol-Attn style adaptive threshold)
  common keys: B (block tokens), pool=1 adds one count-weighted summary (mean k, mean v) term per DROPPED block, text=1 (default) always keeps text blocks
Error metric: relative L2 of the attention output per head, then mean / worst head; 'cos' = mean cosine over query tokens.
Calibration (from end-to-end video runs on this model, 864x480): sparse in the 2nd step only with ~20% of keys (B=1024, top-k, no summary) kept
quality (PSNR 23.6 dB vs dense-vs-dense 23-26 dB); sparse in the 1st step collapsed the video (16-17 dB). Compare new patterns against
those two reference points computed from the step-1 / step-0 files.
"""
import json, math, os, sys, time
import torch


def parse(spec):
    name, _, rest = spec.partition(":")
    kv = {}
    for p in filter(None, rest.split(",")):
        k, v = p.split("="); kv[k] = float(v) if "." in v else int(v)
    return name, kv


@torch.no_grad()
def sparse_attn(q, k, v, name, kv, text_len, scale):
    """q,k,v: [H,L,D] fp32 on device. Key blocks of size B (kv['B']), query blocks of size Bq (kv['Bq'], default B) that SHARE one key selection.
    Returns (out [H,L,D], kept_fraction)."""
    H, L, D = q.shape
    Bk = kv.get("B", 128); Bq = kv.get("Bq", Bk); M = max(Bk, Bq)
    Lp = math.ceil(L / M) * M; pad = Lp - L; nbk = Lp // Bk; nbq = Lp // Bq
    if pad:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad)); k = torch.nn.functional.pad(k, (0, 0, 0, pad)); v = torch.nn.functional.pad(v, (0, 0, 0, pad))
    valid = torch.arange(Lp, device=q.device) < L
    cntk = valid.view(nbk, Bk).sum(1).float(); cntq = valid.view(nbq, Bq).sum(1).float()
    kb = k.view(H, nbk, Bk, D); vb = v.view(H, nbk, Bk, D)
    kp = kb.sum(2) / cntk.clamp(min=1).view(1, nbk, 1); vp = vb.sum(2) / cntk.clamp(min=1).view(1, nbk, 1)
    qp = q.view(H, nbq, Bq, D).sum(2) / cntq.clamp(min=1).view(1, nbq, 1)
    sb = torch.einsum("hid,hjd->hij", qp, kp) * scale                  # [H,nbq,nbk]
    sb[:, :, cntk == 0] = -float("inf")
    # key blocks overlapping each query block (always kept)
    diag = torch.zeros(nbq, nbk, dtype=torch.bool, device=q.device)
    for i in range(nbq):
        a = (i * Bq) // Bk; b = max(a + 1, ((i + 1) * Bq + Bk - 1) // Bk); diag[i, a:min(b, nbk)] = True
    if name == "dense":
        keep = torch.ones(H, nbq, nbk, dtype=torch.bool, device=q.device)
    elif name == "topk":
        kk = max(1, int(round(kv.get("f", 0.2) * nbk)))
        s2 = sb.clone(); s2[:, diag] = float("inf")
        keep = torch.zeros_like(sb, dtype=torch.bool); keep.scatter_(2, s2.topk(kk, dim=-1).indices, True)
    elif name == "thr":
        m = sb.mean(-1, keepdim=True); sd = sb.std(-1, keepdim=True)
        keep = (sb >= m + kv.get("tau", 1.0) * sd) | diag.unsqueeze(0)
    else:
        raise ValueError(name)
    if kv.get("text", 1):
        keep[:, :, : math.ceil(text_len / Bk)] = True
    keep &= (cntk > 0).view(1, 1, nbk)
    pool = bool(kv.get("pool", 0))
    out = torch.empty(H, Lp, D, device=q.device)
    kept_tok = 0.0; lnc = cntk.clamp(min=1).log()
    for h in range(H):
        Kh = k[h]; Vh = v[h]
        for i in range(nbq):
            Qi = q[h, i * Bq:(i + 1) * Bq]
            ke = keep[h, i]
            tok = ke.repeat_interleave(Bk) & valid
            kept_tok += tok.sum().item() * cntq[i].item()
            S = (Qi @ Kh.T) * scale
            S = S.masked_fill(~tok.unsqueeze(0), -float("inf"))
            if pool:
                drop = (~ke) & (cntk > 0)
                Sp = ((Qi @ kp[h].T) * scale + lnc).masked_fill(~drop.unsqueeze(0), -float("inf"))
                A = torch.softmax(torch.cat([S, Sp], 1), 1)
                out[h, i * Bq:(i + 1) * Bq] = A[:, :Lp] @ Vh + A[:, Lp:] @ vp[h]
            else:
                out[h, i * Bq:(i + 1) * Bq] = torch.softmax(S, 1) @ Vh
    return out[:, :L], kept_tok / (H * L * L)


def main():
    root = sys.argv[1]; specs = sys.argv[2:] or ["topk:B=128,f=0.2", "topk:B=128,f=0.2,pool=1", "thr:B=128,tau=1.0", "thr:B=128,tau=1.0,pool=1"]
    meta = json.load(open(os.path.join(root, "meta.json")))
    text_len = next((s[1] - s[0] for s in meta["segments"] if s[2] == "text"), meta["signature"][0])
    dev = "xpu" if torch.xpu.is_available() else "cpu"
    files = sorted(f for f in os.listdir(root) if f.endswith(".pt"))
    if os.environ.get("EVAL_FILES"): files = [f for f in files if f in os.environ["EVAL_FILES"].split(",")]
    print(f"device {dev}  text_len {text_len}  seq {meta['seq_len']}  files {files}")
    for f in files:
        d = torch.load(os.path.join(root, f))
        q, k, v = (d[x][0].to(dev).float() for x in "qkv")
        scale = 1.0 / math.sqrt(q.shape[-1])
        t0 = time.time(); ref, _ = sparse_attn(q, k, v, "dense", {"B": 256}, text_len, scale)
        print(f"\n== {f}  (dense ref {time.time()-t0:.0f}s)")
        for spec in specs:
            name, kv = parse(spec)
            t0 = time.time(); o, frac = sparse_attn(q, k, v, name, kv, text_len, scale)
            rel = ((o - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1))
            cos = torch.nn.functional.cosine_similarity(o.reshape(-1, o.shape[-1]), ref.reshape(-1, ref.shape[-1]), dim=-1).mean()
            print(f"  {spec:42s} keep {frac*100:5.1f}%  relL2 mean {rel.mean():.4f} worst {rel.max():.4f}  cos {cos:.4f}   ({time.time()-t0:.0f}s)")
        del q, k, v, ref


if __name__ == "__main__":
    main()
