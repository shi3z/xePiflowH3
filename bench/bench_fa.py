import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, time, sys, torch.nn.functional as F
from fa_triton import fa
dev='xpu'; H=56; D=128; L=15491
q,k,v=[torch.randn(1,H,L,D,device=dev,dtype=torch.bfloat16) for _ in range(3)]
ref=F.scaled_dot_product_attention(q,k,v)
def t(f,n=3):
    f();torch.xpu.synchronize();a=time.time()
    for _ in range(n):f()
    torch.xpu.synchronize();return (time.time()-a)/n*1e3
fl=4*L*L*H*D/1e12
print('sdpa',t(lambda:F.scaled_dot_product_attention(q,k,v)))
for BM,BN,w,st in [(128,64,8,2),(128,32,8,2),(256,32,16,2),(128,64,16,2),(64,64,4,2),(128,128,16,2),(256,64,32,2)]:
    try:
        o=fa(q,k,v,BM,BN,w,st); ms=t(lambda:fa(q,k,v,BM,BN,w,st))
        print(BM,BN,w,st,f'{ms:.1f}ms {fl/ms*1e3:.0f}TF relerr {((o.float()-ref.float()).norm()/ref.float().norm()).item():.1e}')
    except Exception as e: print(BM,BN,w,st,'ERR',str(e)[:120])
