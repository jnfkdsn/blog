"""Only selected rows, one log probability per row. Retain separate tests for fixed logits."""
import triton
import triton.language as tl
from common import torch, save, events, med, single
from layer import get, IDS

@triton.jit
def score(X,W,T,U,DEBUG,M:tl.constexpr,V:tl.constexpr,D:tl.constexpr,DUMP:tl.constexpr):
    block=tl.program_id(0)
    i=tl.arange(0,16)
    j=block*128+tl.arange(0,128)
    k=tl.arange(0,64)
    z=tl.full((16,128),0.,tl.float32)
    for p in range(D//64):
        a=tl.load(X+i[:,None]*D+64*p+k[None,:],i[:,None]<M,0.)
        b=tl.load(W+j[None,:]*D+64*p+k[:,None],j[None,:]<V,0.)
        z=tl.dot(a,b,z)
    # Round as if writing BF16 logits, then reduce in FP32.
    f=tl.where(j[None,:]<V,z.to(tl.bfloat16).to(tl.float32),-float("inf"))
    if DUMP:
        tl.store(DEBUG+i[:,None]*V+j[None,:],f,(i[:,None]<M)&(j[None,:]<V))
    peak=tl.max(f,axis=1)
    mass=tl.sum(tl.exp(f-peak[:,None]),axis=1)
    target=tl.load(T+i,i<M,0)
    item=tl.max(tl.where(j[None,:]==target[:,None],f,-float("inf")),axis=1)
    off=i*(3*tl.cdiv(V,128))+block*3
    tl.store(U+off,peak,i<M)
    tl.store(U+off+1,mass,i<M)
    tl.store(U+off+2,item,i<M)

def finish(u):
    m,d,t=u.unbind(-1)
    b=m.amax(-1)
    mass=(d*(m-b[:,None]).exp()).sum(-1)
    return (t.amax(-1)-b)-mass.log()

def stable5(x):
    return x.argsort(dim=-1,descending=True,stable=True)[:,:5]

@torch.inference_mode()
def run():
    net,x,_,_=get()
    h=net.model(input_ids=torch.tensor([IDS],device=x.device),use_cache=False).last_hidden_state[0]
    take=torch.tensor([4,17],device=h.device)
    t=torch.tensor(IDS,device=h.device)[take+1]
    s=h[take]
    w=net.lm_head.weight
    v,d=w.shape
    assert v==151936 and d==2048 and v%128==0 and s.is_contiguous() and w.is_contiguous()
    u=torch.empty((2,v//128,3),device=h.device)
    def project():
        score[(v//128,)](s,w,t,u,None,2,v,d,False,num_warps=4)
        return finish(u)
    def logp(z):
        return z.float().log_softmax(-1).gather(1,t[:,None]).flatten()
    def select():
        return logp(net.lm_head(s))
    def full():
        return logp(net.lm_head(h)[take])
    z=net.lm_head(s)
    ref=z.double().log_softmax(-1).gather(1,t[:,None]).flatten()
    # Same BF16 inputs to both reductions. No second matrix multiplication.
    chunks=z.double().view(2,-1,128)
    peak=chunks.amax(-1)
    mass=(chunks-peak[:,:,None]).exp().sum(-1)
    tok=torch.full_like(peak,-torch.inf)
    tok.scatter_(1,t[:,None]//128,z.double().gather(1,t[:,None]))
    fixed=finish(torch.stack((peak,mass,tok),-1))
    local=chunks.argsort(dim=-1,descending=True,stable=True)[:,:,:5]
    idx=(local+128*torch.arange(v//128,device=h.device)[None,:,None]).flatten(1)
    items=z.gather(1,idx)
    top=idx.gather(1,stable5(items))
    assert torch.equal(top,stable5(z))
    assert (fixed-ref).abs().max()<1e-11
    got=project()
    # Recomputed projection can change BF16 rounding. Bound the observed difference.
    torch.testing.assert_close(got.double(),ref,atol=.13,rtol=0)
    # Outside timing, also materialize the rounded logits and check all three summaries.
    probe=torch.empty_like(z)
    states=torch.empty_like(u)
    score[(v//128,)](s,w,t,states,probe,2,v,d,True,num_warps=4)
    assert torch.equal(u,states)
    probe_ref=probe.double().log_softmax(-1).gather(1,t[:,None]).flatten()
    diagnostic=dict(equal_summaries=True,different=(probe!=z).sum(-1).tolist(),
                    max_logits=(probe-z).abs().amax(-1).tolist(),top=stable5(probe).tolist(),
                    fp64=probe_ref.tolist(),score_delta=(probe_ref-ref).tolist(),
                    reduction_delta=(got.double()-probe_ref).tolist())
    out=dict(diagnostic=diagnostic,rows=take.tolist(),target=t.tolist(),ref=ref.tolist(),fixed=fixed.tolist(),
             top=top.tolist(),all=full().tolist(),selected=select().tolist(),tiles=got.tolist())
    samples=events(dict(full=single(full),selected=single(select),tiles=single(project)),repeat=5)
    print(out,med(samples))
    save('vocab',triton=triton.__version__,ids=IDS,result=out,samples_us=samples)

if __name__=='__main__':
    run()
