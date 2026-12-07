import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import sys, torch
import comfy_kitchen.backends.eager.quantization as eq
from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
from int8fast import int8_linear_fast
torch.manual_seed(1); dev='xpu'; M,N,K=4096,5376,7168
x=torch.randn(M,K,device=dev,dtype=torch.bfloat16)
w=torch.randint(-127,127,(N,K),device=dev,dtype=torch.int8); ws=torch.rand(N,device=dev)*1e-3+1e-4
h=_build_hadamard(256,device=dev,dtype=torch.float32)
# reference: dequantized weight rotated back is W_rot; y = (x@H_blk) @ W_rot^T  (fp32)
xr=(x.float().reshape(M,K//256,256)@h).reshape(M,K)
ref=xr@(w.float()*ws[:,None]).T
a=eq.int8_linear(x,w,ws,None,torch.bfloat16,True,256).float(); b=int8_linear_fast(x,w,ws,None,torch.bfloat16,True,256).float()
bias=torch.randn(N,device=dev,dtype=torch.bfloat16); c=int8_linear_fast(x,w,ws,bias,torch.bfloat16,True,256).float()
n=lambda t:((t-ref).norm()/ref.norm()).item()
print('eager vs fp32 ref',n(a),'| fused vs fp32 ref',n(b),'| fused+bias vs ref+bias',(((c-(ref+bias.float())).norm())/ref.norm()).item())
