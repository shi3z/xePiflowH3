"""Adaptive block-sparse attention for XPU (Sol-Attn style).
Per (head, query block): top-k key blocks by pooled q.k score are attended exactly; every other block contributes ONE pooled
(mean-key, mean-value) term weighted by its token count, so it stays in the softmax denominator. Implemented as ONE batched
oneDNN SDPA per head chunk; the log-count weight rides in an extra head-dim channel (D 128 -> 192) so no mask is needed.
The <B-token tail is attended by every query block; tail queries attend densely."""
import math, torch, torch.nn.functional as F

NEG = -30000.0

def sparse_sdpa(q, k, v, B=1024, kk=4, dense_sdpa=F.scaled_dot_product_attention, pooled=False, hc=14):
    _, H, L, D = q.shape                      # q,k,v: [1,H,L,D]
    nb = L // B; T = nb * B
    if nb <= kk + 1:
        return dense_sdpa(q, k, v)
    q0, k0, v0 = q[0], k[0], v[0]
    qb = q0[:, :T].view(H, nb, B, D); kb = k0[:, :T].view(H, nb, B, D); vb = v0[:, :T].view(H, nb, B, D)
    qp = qb.mean(2, dtype=torch.float32); kp = kb.mean(2, dtype=torch.float32)       # [H,nb,D]
    s = torch.bmm(qp, kp.transpose(1, 2))
    s.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    sel = s.topk(kk, dim=-1).indices                                                  # [H,nb,kk]
    scale = 1.0 / math.sqrt(D)
    tail = L - T
    out = torch.empty_like(q)
    if pooled:
        kpb = kp.to(q.dtype); vpb = vb.mean(2, dtype=torch.float32).to(q.dtype)      # [H,nb,D]
        lnB = math.log(B) / scale
    for h0 in range(0, H, hc):
        h1 = min(H, h0 + hc); n = h1 - h0
        flat = (torch.arange(n, device=q.device)[:, None, None] * nb + sel[h0:h1]).reshape(-1)
        kg = kb[h0:h1].reshape(n * nb, B * D).index_select(0, flat).view(n * nb, kk * B, D)
        vg = vb[h0:h1].reshape(n * nb, B * D).index_select(0, flat).view(n * nb, kk * B, D)
        parts_k, parts_v = [kg], [vg]
        if tail:
            parts_k.append(k0[h0:h1, T:].unsqueeze(1).expand(n, nb, tail, D).reshape(n * nb, tail, D))
            parts_v.append(v0[h0:h1, T:].unsqueeze(1).expand(n, nb, tail, D).reshape(n * nb, tail, D))
        Qc = qb[h0:h1].reshape(n * nb, B, D)
        if not pooled:
            Kc = torch.cat(parts_k, 1); Vc = torch.cat(parts_v, 1)
            o = dense_sdpa(Qc.unsqueeze(0), Kc.unsqueeze(0), Vc.unsqueeze(0))[0]
        else:
            ex = D + 64                                                                # augmented head dim (192 for D=128)
            lk = kk * B + tail
            Kc = torch.zeros(n * nb, lk + nb, ex, dtype=q.dtype, device=q.device)
            Kc[:, :kk * B, :D] = kg
            if tail: Kc[:, kk * B:lk, :D] = parts_k[1]
            Kc[:, lk:, :D] = kpb[h0:h1].unsqueeze(1).expand(n, nb, nb, D).reshape(n * nb, nb, D)
            bias = torch.full((n, nb, nb), lnB, device=q.device)                       # pooled-key log weight
            bias.scatter_(2, sel[h0:h1], NEG)                                          # selected blocks: removed from pooled set
            Kc[:, lk:, D] = bias.reshape(n * nb, nb).to(q.dtype)
            Vc = torch.zeros(n * nb, lk + nb, D, dtype=q.dtype, device=q.device)
            Vc[:, :kk * B] = vg
            if tail: Vc[:, kk * B:lk] = parts_v[1]
            Vc[:, lk:] = vpb[h0:h1].unsqueeze(1).expand(n, nb, nb, D).reshape(n * nb, nb, D)
            Qa = torch.zeros(n * nb, B, ex, dtype=q.dtype, device=q.device)
            Qa[:, :, :D] = Qc; Qa[:, :, D] = 1.0
            o = dense_sdpa(Qa.unsqueeze(0), Kc.unsqueeze(0), Vc.unsqueeze(0), scale=scale)[0]
        out[0, h0:h1, :T] = o.view(n, nb, B, D).reshape(n, T, D)
    if tail:
        out[:, :, T:] = dense_sdpa(q[:, :, T:], k, v)
    return out
