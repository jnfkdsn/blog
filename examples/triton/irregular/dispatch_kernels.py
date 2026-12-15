"""GPU routing metadata, pack and output-owned combine; Triton 3.8.0.

Count uses one CTA per expert and O(E*T*k) comparisons for clarity.
The permutation uses unique atomic reservation; order inside an expert can vary.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def count_kernel(IDs,Counts,A:tl.constexpr,B:tl.constexpr):
    e=tl.program_id(0)
    r=tl.arange(0,B)
    count=tl.full((),0,tl.int32)
    for start in range(tl.cdiv(A,B)):
        q=start*B+r
        value=tl.load(IDs+q,q<A,other=-1)
        count+=tl.sum(((value==e)&(q<A)).to(tl.int32),0)
    tl.store(Counts+e,count)


@tr.jit
def prefix_kernel(Counts,Offsets,Cursor,E:tl.constexpr,B:tl.constexpr):
    e=tl.arange(0,B)
    counts=tl.load(Counts+e,e<E,other=0)
    ends=tl.cumsum(counts,0)
    tl.store(Offsets+e+1,ends,e<E)
    tl.store(Offsets,0)
    tl.store(Cursor+e,0,e<E)


@tr.jit
def permutation_kernel(IDs,Offsets,Cursor,P,Inverse,A:tl.constexpr,B:tl.constexpr):
    q=tl.program_id(0)*B+tl.arange(0,B)
    e=tl.load(IDs+q,q<A,other=0)
    start=tl.load(Offsets+e)
    local=tl.atomic_add(Cursor+e,1,mask=q<A,sem='relaxed')
    position=start+local
    tl.store(P+position,q,q<A)
    tl.store(Inverse+q,position,q<A)


@tr.jit
def pack_kernel(X,P,Y,A:tl.constexpr,D:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    n=tl.program_id(0)*B+tl.arange(0,B)
    row=n//D; col=n%D
    q=tl.load(P+row,row<A,other=0)
    value=tl.load(X+(q//K)*D+col,n<A*D,other=0)
    tl.store(Y+n,value,n<A*D)


@tr.jit
def combine_kernel(Z,Inverse,Weights,Y,T:tl.constexpr,D:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    n=tl.program_id(0)*B+tl.arange(0,B)
    t=n//D; col=n%D
    acc=tl.full((B,),0,tl.float32)
    for s in tl.static_range(K):
        q=t*K+s
        p=tl.load(Inverse+q,t<T,other=0)
        alpha=tl.load(Weights+q,t<T,other=0).to(tl.float32)
        value=tl.load(Z+p*D+col,n<T*D,other=0).to(tl.float32)
        acc+=value*alpha
    tl.store(Y+n,acc,n<T*D)


class Dispatch:
    def __init__(self,t,d,k,experts,device='cuda',dtype=torch.float16):
        self.t,self.d,self.k,self.e=t,d,k,experts
        a=t*k
        self.counts=torch.empty(experts,device=device,dtype=torch.int32)
        self.offsets=torch.empty(experts+1,device=device,dtype=torch.int32)
        self.cursor=torch.empty_like(self.counts)
        self.permutation=torch.empty(a,device=device,dtype=torch.int32)
        self.inverse=torch.empty_like(self.permutation)
        self.packed=torch.empty((a,d),device=device,dtype=dtype)
        self.output=torch.empty((t,d),device=device,dtype=dtype)

    def metadata(self,ids):
        # Caller validates all ids are in [0,E); no host read in this execution path.
        a=self.t*self.k
        count_kernel[(self.e,)](ids,self.counts,a,256)
        prefix_kernel[(1,)](self.counts,self.offsets,self.cursor,self.e,tr.next_power_of_2(self.e))
        if a: permutation_kernel[(tr.cdiv(a,256),)](ids,self.offsets,self.cursor,self.permutation,self.inverse,a,256)

    def pack(self,x):
        n=self.t*self.k*self.d
        if n: pack_kernel[(tr.cdiv(n,256),)](x,self.permutation,self.packed,self.t*self.k,self.d,self.k,256)
        return self.packed

    def combine(self,z,weights):
        n=self.t*self.d
        if n: combine_kernel[(tr.cdiv(n,256),)](z,self.inverse,weights,self.output,self.t,self.d,self.k,256)
        return self.output
