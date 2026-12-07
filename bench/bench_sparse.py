import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, time, sys
import torch.nn.functional as F
from sparse_attn import sparse_sdpa
H,D,L=56,128,15491
torch.manual_seed(0)
# structured data so top-k is meaningful: smooth in token index
def mk():
    base=torch.randn(1,H,L//256+1,D,device='xpu',dtype=torch.bfloat16).repeat_interleave(256,2)[:,:,:L]
    return (base+0.5*torch.randn(1,H,L,D,device='xpu',dtype=torch.bfloat16))
q,k,v=mk(),mk(),torch.randn(1,H,L,D,device='xpu',dtype=torch.bfloat16)
def t(f,n=5):
    f();torch.xpu.synchronize();a=time.time()
    for _ in range(n):f()
    torch.xpu.synchronize();return (time.time()-a)/n*1e3
ref=F.scaled_dot_product_attention(q,k,v)
print('dense',round(t(lambda:F.scaled_dot_product_attention(q,k,v)),1),'ms')
for B,kk in [(1024,4),(1024,3),(512,8),(512,6),(2048,2)]:
    o=sparse_sdpa(q,k,v,B,kk); ms=t(lambda:sparse_sdpa(q,k,v,B,kk))
    cos=F.cosine_similarity(o.float().flatten(2),ref.float().flatten(2),dim=-1).mean().item()
    print(f'B={B} kk={kk} keep~{kk*B/L:.0%}: {ms:.1f} ms  cos vs dense {cos:.4f}')
