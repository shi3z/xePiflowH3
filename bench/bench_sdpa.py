import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, time, torch.nn.functional as F
dev='xpu'; H=56; D=128
def t(f,n=5):
    f();torch.xpu.synchronize();a=time.time()
    for _ in range(n):f()
    torch.xpu.synchronize();return (time.time()-a)/n*1e3
for L in (15491, 15488, 15616, 16384):
    for dt in (torch.bfloat16, torch.float16):
        q,k,v=[torch.randn(1,H,L,D,device=dev,dtype=dt) for _ in range(3)]
        ms=t(lambda:F.scaled_dot_product_attention(q,k,v)); fl=4*L*L*H*D/1e12
        print(f"L={L} {str(dt)[6:]} {ms:.1f}ms {fl/ms*1e3:.0f} TFLOPS")
# strided (B,L,H,D)->transpose view like model code
L=15491;q,k,v=[torch.randn(1,L,H,D,device=dev,dtype=torch.bfloat16).transpose(1,2) for _ in range(3)]
print('transposed view',t(lambda:F.scaled_dot_product_attention(q,k,v)),'ms')
