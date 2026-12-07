import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, time
H,D,L,B,kk=56,128,15491,1024,3; nb=L//B; T=nb*B; dev='xpu'
def t(f,n=8):
    f();torch.xpu.synchronize();a=time.time()
    for _ in range(n):f()
    torch.xpu.synchronize();return (time.time()-a)/n*1e3
k=torch.randn(1,H,L,D,device=dev,dtype=torch.bfloat16); q=torch.randn_like(k)
kb=k[0,:,:T].view(H,nb,B,D); qb=q[0,:,:T].view(H,nb,B,D)
sel=torch.stack([torch.randperm(nb,device=dev)[:kk] for _ in range(H*nb)]).view(H,nb,kk)
hi=torch.arange(H,device=dev)[:,None,None]
print('adv-index gather',t(lambda:kb[hi,sel].reshape(H*nb,kk*B,D)))
flat=(hi*nb+sel).reshape(-1)
kf=kb.reshape(H*nb,B*D)
print('index_select rows',t(lambda:kf.index_select(0,flat).view(H*nb,kk*B,D)))
a=kf.index_select(0,flat).view(H*nb,kk*B,D); b=kb[hi,sel].reshape(H*nb,kk*B,D); print(' equal',torch.equal(a,b))
print('pool float()+mean',t(lambda:qb.float().mean(2)))
print('pool mean(dtype=f32)',t(lambda:qb.mean(2,dtype=torch.float32)))
print('pool sum via view-reshape bmm',t(lambda:torch.matmul(torch.ones(1,1,B,device=dev,dtype=torch.bfloat16),qb).squeeze(2)))
s=torch.randn(H,nb,nb,device=dev); print('topk',t(lambda:s.topk(kk,-1)))
