import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, time, torch.nn.functional as F
H,D,L,B,kk=56,128,15491,1024,3; nb=L//B; T=nb*B
dev='xpu'
def t(f,n=5):
    f();torch.xpu.synchronize();a=time.time()
    for _ in range(n):f()
    torch.xpu.synchronize();return (time.time()-a)/n*1e3
q=torch.randn(1,H,L,D,device=dev,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)
qb=q[0,:,:T].view(H,nb,B,D);kb=k[0,:,:T].view(H,nb,B,D);vb=v[0,:,:T].view(H,nb,B,D)
sel=torch.stack([torch.randperm(nb,device=dev)[:kk] for _ in range(H*nb)]).view(H,nb,kk)
hi=torch.arange(H,device=dev)[:,None,None]
print('pool+score+topk',t(lambda:(torch.bmm(qb.float().mean(2),kb.float().mean(2).transpose(1,2)).topk(kk,-1))))
print('gather K',t(lambda:kb[hi,sel].reshape(H*nb,kk*B,D)))
kg=kb[hi,sel].reshape(H*nb,kk*B,D); vg=vb[hi,sel].reshape(H*nb,kk*B,D)
Qs=qb.reshape(1,H*nb,B,D); 
print('batched sdpa (1,840,1024,128)x(…,3072)',t(lambda:F.scaled_dot_product_attention(Qs,kg.unsqueeze(0),vg.unsqueeze(0))))
fl=4*H*nb*B*(kk*B)*D/1e12; print(' -> TFLOPS',fl/ (t(lambda:F.scaled_dot_product_attention(Qs,kg.unsqueeze(0),vg.unsqueeze(0)))/1e3))
# alternative layout: batch=H*nb as BATCH dim, 1 head
print('sdpa batch-dim layout',t(lambda:F.scaled_dot_product_attention(Qs.transpose(0,1),kg.unsqueeze(1),vg.unsqueeze(1))))
# per-head loop alternative: one SDPA per head with nb q-blocks batched via seq? (heads=nb)
kgh=kg.view(H,nb,kk*B,D); vgh=vg.view(H,nb,kk*B,D); qh=qb
print('per-head loop (56 calls, heads=nb)',t(lambda:[F.scaled_dot_product_attention(qh[h:h+1],kgh[h:h+1],vgh[h:h+1]) for h in range(H)]))
print('tail dense',t(lambda:F.scaled_dot_product_attention(q[:,:,T:],k,v)))
