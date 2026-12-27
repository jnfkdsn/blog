"""Same split and same online reduction. FP16, explicit restore, or fused 2-bit load."""
import json
import os
import sys
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench import device, measure, rel, kernels
from history import sealed
from append import keys,values,restore


@triton.jit
def block(Q,B,S,h,i,t,d,L:tl.constexpr,KEY:tl.constexpr,ONCE:tl.constexpr):
    if ONCE:
        loc=(h*L+t[:,None])*32+tl.arange(0,32)[None,:]
        byte=tl.load(Q+loc).to(tl.int32)
        even=tl.join(byte&3,(byte>>4)&3)
        odd=tl.join((byte>>2)&3,byte>>6)
        q=tl.reshape(tl.join(even,odd),(32,128))
    else:
        code=tl.load(Q+(h*L+t[:,None])*32+d[None,:]//4).to(tl.int32)
        q=(code >> (2*(d[None,:]%4)))&3
    if KEY:
        j=(h*(L//32)+i)*128+d
        a=tl.load(S+j)[None,:]
        b=tl.load(B+j)[None,:]
    else:
        j=(h*L+t[:,None])*4+d[None,:]//32
        a=tl.load(S+j)
        b=tl.load(B+j)
    return (q.to(tl.float32)*a+b).to(tl.float16)


@triton.jit
def read_block(K,KB,KS,V,VB,VS,TAIL,h,i,L:tl.constexpr,ONCE:tl.constexpr):
    t=i*32+tl.arange(0,32)
    d=tl.arange(0,128)
    k=block(K,KB,KS,h,i,t,d,L,True,ONCE)
    if i==(L//32-1):
        v=tl.load(TAIL+(h*32+tl.arange(0,32)[:,None])*128+d[None,:])
    else:
        v=block(V,VB,VS,h,i,t,d,L-32,False,ONCE)
    return k,v


@triton.jit
def expand(K,KB,KS,V,VB,VS,TAIL,OUT1,OUT2,L:tl.constexpr,ONCE:tl.constexpr):
    h=tl.program_id(0)
    i=tl.program_id(1)
    k,v=read_block(K,KB,KS,V,VB,VS,TAIL,h,i,L,ONCE)
    rows=h*L+i*32+tl.arange(0,32)
    loc=rows[:,None]*128+tl.arange(0,128)[None,:]
    tl.store(OUT1+loc,k)
    tl.store(OUT2+loc,v)


@triton.jit
def segment(Q,K,KB,KS,V,VB,VS,TAIL,A,ML,L:tl.constexpr,COMPRESSED:tl.constexpr):
    h=tl.program_id(0)
    part=tl.program_id(1)
    d=tl.arange(0,128)
    q=tl.load(Q+h*128+d).to(tl.float32)
    high=-float('inf')
    total=0.
    acc=tl.zeros((128,),tl.float32)
    for i in range(part*16,part*16+16):
        if COMPRESSED:
            k,v=read_block(K,KB,KS,V,VB,VS,TAIL,h,i,L,COMPRESSED==2)
        else:
            loc=(h*L+i*32+tl.arange(0,32)[:,None])*128+d[None,:]
            k=tl.load(K+loc)
            v=tl.load(V+loc)
        z=tl.sum(k.to(tl.float32)*q[None,:],1)*0.08838834764831845
        new=tl.maximum(high,tl.max(z,0))
        decay=tl.exp(high-new)
        p=tl.exp(z-new)
        acc=acc*decay+tl.sum(p[:,None]*v.to(tl.float32),0)
        total=total*decay+tl.sum(p,0)
        high=new
    idx=h*(L//512)+part
    tl.store(A+idx*128+d,acc)
    tl.store(ML+2*idx,high)
    tl.store(ML+2*idx+1,total)


@triton.jit
def combine(A,ML,Y,P:tl.constexpr):
    h=tl.program_id(0)
    p=h*P+tl.arange(0,P)
    d=tl.arange(0,128)
    m=tl.load(ML+2*p)
    den=tl.load(ML+2*p+1)
    f=tl.exp(m-tl.max(m,0))
    a=tl.load(A+p[:,None]*128+d[None,:])
    tl.store(Y+h*128+d,tl.sum(f[:,None]*a,0)/tl.sum(f*den,0))


def run(h,l):
    parts=l//512
    assert l%512==0 and parts&(parts-1)==0
    k,v=torch.randn(2,h,l,128,device='cuda',dtype=torch.float16)
    q=torch.randn(h,128,device='cuda',dtype=torch.float16)
    data=(*keys(k),*values(v[:,:-32]),v[:,-32:].clone().contiguous())
    data=tuple(x.contiguous() for x in data)
    u,z=sealed(k,v)
    assert torch.equal(u,restore(data[:3],True))
    assert torch.equal(z[:,:-32],restore(data[3:6],False))
    def expand_all(once=False):
        a,b=torch.empty_like(k),torch.empty_like(v)
        expand[(h,l//32)](*data,a,b,l,once,num_warps=4)
        return a,b
    for once in (True,False):
        a,b=expand_all(once)
        assert torch.equal(a,u) and torch.equal(b,z)
    def attend(ks,vs,fused=0):
        num=torch.empty(h,parts,128,device='cuda')
        ml=torch.empty(h,parts,2,device='cuda')
        y=torch.empty(h,128,device='cuda')
        operands=data if fused else (ks,None,None,vs,None,None,None)
        compiled=segment[(h,parts)](q,*operands,num,ml,l,fused,num_warps=4)
        if dump and l==512:
            tag=['plain','fused','join'][fused]
            (Path(dump)/(tag+'.ttgir')).write_text(compiled.asm['ttgir'])
        combine[(h,)](num,ml,y,parts)
        return y
    def ref(x,y):
        a=(x.float()*q[:,None].float()).sum(2)/128**.5
        return (a.softmax(1)[:,:,None]*y.float()).sum(1)
    functions=dict(half=lambda:attend(k,v),cached=lambda:attend(a,b),
                   expand=lambda:attend(*expand_all()),fused=lambda:attend(None,None,1),
                   join=lambda:attend(None,None,2))
    dump=os.getenv('DUMP_LAYOUT')
    y=functions['fused']()
    joined=functions['join']()
    cached=functions['cached']()
    assert torch.equal(cached,functions['expand']())
    dump=None
    gap=rel(y,cached)
    print(l,gap,(y-cached).abs().max().item(),file=sys.stderr)
    high,low=ref(k,v),ref(u,z)
    assert max(rel(joined,low),gap,rel(y,low),rel(cached,low),rel(functions['half'](),high))<2e-5
    size=sum(x.nbytes for x in data)
    assert size==h*(48*(2*l-32)+32*256)
    return dict(bytes=size,join=rel(joined,low),join_gap=rel(joined,cached),same=rel(y,low),cached=rel(cached,low),gap=gap,against_fp16=rel(y,high),
                time=measure(functions),kernels={s:kernels(f) for s,f in functions.items()})


if __name__=='__main__':
    env=device(3838,1300)
    print(json.dumps(dict(env=env,heads=16,data={l:run(16,l) for l in (512,4096,16384)})))
