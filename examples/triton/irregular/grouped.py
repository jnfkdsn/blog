"""Row-grouped GEMM with runtime offsets, optional indirect A and static workers.

Weights [E,K,N]; output rows follow packed assignment order. All tail axes
are masked. GATHER=True reads X[P[packed_row]//TOPK, k] instead of a packed A.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def grouped_kernel(A,W,C,Offsets,P,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,
                   WORKERS:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
                   GATHER:tl.constexpr,TOPK:tl.constexpr):
    task=tl.program_id(0)
    begin=0
    cols=tl.arange(0,BN)
    inner=tl.arange(0,BK)
    for e in range(E):
        first=tl.load(Offsets+e)
        last=tl.load(Offsets+e+1)
        m=last-first
        tasks=tl.cdiv(m,BM)*tl.cdiv(N,BN)
        end=begin+tasks
        while (task>=begin)&(task<end):
            local=task-begin
            tile_m=local//tl.cdiv(N,BN)
            tile_n=local%tl.cdiv(N,BN)
            rm=tile_m*BM+tl.arange(0,BM)
            rn=tile_n*BN+cols
            source_row=first+rm
            if GATHER:
                q=tl.load(P+source_row,rm<m,other=0)
                source_row=q//TOPK
            acc=tl.zeros((BM,BN),tl.float32)
            for block in range(tl.cdiv(K,BK)):
                rk=block*BK+inner
                av=tl.load(A+source_row[:,None]*K+rk[None,:],(rm[:,None]<m)&(rk[None,:]<K),other=0)
                bv=tl.load(W+e*K*N+rk[:,None]*N+rn[None,:],(rk[:,None]<K)&(rn[None,:]<N),other=0)
                acc+=tl.dot(av,bv)
            tl.store(C+(first+rm[:,None])*N+rn[None,:],acc,(rm[:,None]<m)&(rn[None,:]<N))
            task+=WORKERS
        begin=end


@tr.jit
def activation_kernel(H,Z,A:tl.constexpr,F:tl.constexpr,B:tl.constexpr):
    q=tl.program_id(0)*B+tl.arange(0,B)
    row=q//F; col=q%F
    g=tl.load(H+row*(2*F)+col,q<A*F,other=0).to(tl.float32)
    u=tl.load(H+row*(2*F)+F+col,q<A*F,other=0).to(tl.float32)
    z=g*tl.sigmoid(g)*u
    tl.store(Z+q,z,q<A*F)


def launch(a,w,out,offsets,permutation,*,workers=24,bm=16,bn=32,bk=32,gather=False,topk=1):
    e,k,n=w.shape
    return grouped_kernel[(workers,)](a,w,out,offsets,permutation,k,n,e,workers,bm,bn,bk,gather,topk,
                                      num_warps=4,num_stages=2)


def activate(h,z):
    a,f=z.shape
    if a: activation_kernel[(tr.cdiv(a*f,256),)](h,z,a,f,256)


def task_map(counts,n,bm=16,bn=32):
    tasks=[]
    for e,m in enumerate(counts):
        for mi in range(tr.cdiv(m,bm)):
            for ni in range(tr.cdiv(n,bn)):
                tasks.append((e,mi,ni))
    return tasks
