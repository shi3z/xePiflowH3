import sys, os, math, torch; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_nodes"))
from int8_attn_emu import int8_attn
import torch.nn.functional as F, time
d = torch.load(sys.argv[1]); q, k, v = (d[x].to("xpu") for x in "qkv")
ref = F.scaled_dot_product_attention(q, k, v)
torch.xpu.synchronize(); t = time.time(); o = int8_attn(q, k, v); torch.xpu.synchronize()
rel = ((o - ref).float().flatten(2).norm(dim=2) / ref.float().flatten(2).norm(dim=2))
print(f"int8 emu vs bf16 dense: relL2 mean {rel.mean():.4f} worst {rel.max():.4f}  ({time.time()-t:.1f}s)")
