import sys, os, math, json, torch; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_nodes"))
from spark_attn import spark_sdpa
import torch.nn.functional as F
d = torch.load(sys.argv[1]); q, k, v = (d[x].to("xpu") for x in "qkv"); V0 = 506
ref = F.scaled_dot_product_attention(q, k, v)
for rb in (False, True):
    for rho in (0.1, 0.2):
        torch.xpu.synchronize(); import time; t = time.time()
        o = spark_sdpa(q, k, v, V0, rho, dense_sdpa=F.scaled_dot_product_attention, use_reblock=rb); torch.xpu.synchronize()
        rel = ((o - ref)[0, :, V0:].float().flatten(1).norm(dim=1) / ref[0, :, V0:].float().flatten(1).norm(dim=1))
        print(f"reblock={rb} rho={rho} relL2 mean {rel.mean():.4f} worst {rel.max():.4f}  {time.time()-t:.1f}s")
