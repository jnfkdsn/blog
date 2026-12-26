"""Shared-prefix workloads. All positions in this file are ZERO-based."""
from measure import *
import math, os

PAGE=16
LEN=(1025,3073)
HQ,HK,D=16,8,128


def integers(xs):
    return torch.tensor(xs,dtype=torch.int32,device='cuda')


def states(model=False):
    # The two requests share exactly one physical page. After it, vary phase and stride.
    total=sum(LEN)+2
    if not model:
        buf=torch.randn(total,HQ+2*HK,D,dtype=torch.bfloat16,device='cuda')
        buf[LEN[0]+1:LEN[0]+17]=buf[:16]
        return tuple(t.contiguous() for t in buf.split([HQ,HK,HK],1))
    from layer import get, IDS
    from history import rotate
    net,_,_,_=get()
    a=net.model.layers[0]
    attn=a.self_attn
    pos=[i for n in LEN for i in range(n+1)]
    ids=[IDS[(i if b==0 or i<16 else 3*i+5)%len(IDS)]
         for b,n in enumerate(LEN) for i in range(n+1)]
    x=net.model.embed_tokens(integers(ids)[None])
    cos,sin=net.model.rotary_emb(x,integers(pos)[None].long())
    h=a.input_layernorm(x[0])
    q=attn.q_norm(attn.q_proj(h).view(-1,HQ,D))
    k=attn.k_norm(attn.k_proj(h).view(-1,HK,D))
    v=attn.v_proj(h).view(-1,HK,D)
    return rotate(q,cos[0,:,None],sin[0,:,None]),rotate(k,cos[0,:,None],sin[0,:,None]),v


class Pool:
    def __init__(self,source,order='scatter',extra=0):
        assert extra in (0,1)
        q,k,v=source
        self.q=q.split([n+1 for n in LEN])
        self.kv=torch.stack((k,v),1).split([n+1 for n in LEN])
        self.ns=tuple(n+extra for n in LEN)
        # logical A 0..64, logical B shares page 0 then physical labels 65..256
        if order=='scatter':
            perm=torch.randperm(257,generator=torch.Generator().manual_seed(912)).tolist()
        else:
            assert order=='linear'
            perm=list(range(257))
        self.pages=[perm[:65],perm[:1]+perm[65:]]
        self.ids=integers(self.pages[0]+self.pages[1])
        self.end=integers([0,65,258])
        self.tail=integers([1+extra]*2)
        self.data=torch.full((257,2,PAGE,HK,D),torch.nan,device=q.device,dtype=q.dtype)
        self.slots=self.indices()
        a,b=self.slots.split(self.ns)
        assert torch.equal(self.kv[0][:16],self.kv[1][:16])
        self.data[a//16,:,a%16]=self.kv[0][:self.ns[0]]
        self.data[b[16:]//16,:,b[16:]%16]=self.kv[1][16:self.ns[1]]
        self.key=integers([0,self.ns[0],sum(self.ns)])
        assert self.data.isnan().sum()==2*(15-extra)*2*HK*D

    def indices(self):
        seq=[]
        for n,p in zip(self.ns,self.pages):
            t=torch.arange(n,dtype=torch.int32,device='cuda')
            seq.append(integers(p)[t//PAGE]*PAGE+t%PAGE)
        return torch.cat(seq)

    def queries(self,rows):
        assert all(0<r<=n for r,n in zip(rows,self.ns))
        return torch.cat([x[n-r:n] for x,r,n in zip(self.q,rows,self.ns)])

    def oracle(self,q,rows,window=0,global_keys=0,bias=False):
        """FP64 independent of physical pages and of all block metadata."""
        out,stats=[],[]
        for keys,n,x in zip(self.kv,self.ns,q.split(rows)):
            k,v=keys[:n].double().unbind(1)
            s=torch.einsum('ihd,jhd->ihj',x.double(),k.repeat_interleave(2,1))/math.sqrt(D)
            i=torch.arange(n-len(x),n,device='cuda')
            j=torch.arange(n,device='cuda')
            dist=i[:,None]-j
            ok=dist>=0
            if window:
                ok &= (dist<window)|(j<global_keys)
            if bias:
                s-=dist[:,None,:]/256
            s.masked_fill_(~ok[:,None,:],-torch.inf)
            out.append(torch.einsum('ihj,jhd->ihd',s.softmax(-1),v.repeat_interleave(2,1)))
            stats.append(s.logsumexp(-1))
        return torch.cat(out),torch.cat(stats)
