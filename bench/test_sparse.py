import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'custom_nodes'))
import torch, math, sys
import torch.nn.functional as F
from sparse_attn import sparse_sdpa
torch.manual_seed(0); dev='xpu'
H,D,B,nb,tail,kk=3,128,256,6,50,2; L=nb*B+tail
def smooth(): 
    b=torch.randn(1,H,L//64+1,D,device=dev).repeat_interleave(64,2)[:,:,:L]; return (b+0.3*torch.randn(1,H,L,D,device=dev)).bfloat16()
q,k=smooth(),smooth(); v=torch.randn(1,H,L,D,device=dev).bfloat16()
dense=F.scaled_dot_product_attention(q,k,v)
# explicit reference of the intended semantics (fp32): exact over selected blocks + tail, pooled (count-weighted) over others
qf,kf,vf=q.float()[0],k.float()[0],v.float()[0]; T=nb*B; sc=1/math.sqrt(D)
qb=qf[:,:T].view(H,nb,B,D); kb=kf[:,:T].view(H,nb,B,D); vb=vf[:,:T].view(H,nb,B,D)
qp=qb.mean(2); kp=kb.mean(2); vp=vb.mean(2); s=torch.bmm(qp,kp.transpose(1,2)); s.diagonal(dim1=1,dim2=2).fill_(float('inf')); sel=s.topk(kk,-1).indices
ref=torch.zeros(H,L,D,device=dev)
for h in range(H):
    for i in range(nb):
        keep=sel[h,i].tolist(); idx=torch.cat([torch.arange(j*B,(j+1)*B) for j in keep]+[torch.arange(T,L)]).to(dev)
        ke=kf[h,idx]; ve=vf[h,idx]; rest=[j for j in range(nb) if j not in keep]
        kq=kp[h,rest]; vq=vp[h,rest]
        sc_e=(qb[h,i]@ke.T)*sc; sc_p=(qb[h,i]@kq.T)*sc+math.log(B)
        w=torch.softmax(torch.cat([sc_e,sc_p],1),-1)
        ref[h,i*B:(i+1)*B]=w@torch.cat([ve,vq],0)
    ref[h,T:]=torch.softmax((qf[h,T:]@kf[h].T)*sc,-1)@vf[h]
cos=lambda a,b:F.cosine_similarity(a.float().flatten(1),b.float().flatten(1),dim=-1).mean().item()
o_p=sparse_sdpa(q,k,v,B,kk,pooled=True)[0]; o_n=sparse_sdpa(q,k,v,B,kk,pooled=False)[0]
print('pooled impl vs explicit reference  cos %.5f  maxerr %.3e'%(cos(o_p,ref),(o_p.float()-ref).abs().max()))
print('pooled impl vs dense               cos %.5f'%cos(o_p,dense[0]))
print('no-pool impl vs dense              cos %.5f'%cos(o_n,dense[0]))
