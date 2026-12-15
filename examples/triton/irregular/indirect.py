"""Regular, indirect scalar, indirect row, and tile-local gathers."""
import triton as tr
import triton.language as tl


@tr.jit
def direct(X,Y,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(X+i,i<N,other=0)
    tl.store(Y+i,v,i<N)


@tr.jit
def indirect(X,Index,Y,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=tl.load(Index+i,i<N,other=0)
    v=tl.load(X+j.to(tl.int64),i<N,other=0)
    tl.store(Y+i,v,i<N)


@tr.jit
def rows(X,Index,Y,D:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)
    r=tl.load(Index+p).to(tl.int64)
    d=tl.arange(0,B)
    v=tl.load(X+r*D+d,d<D,other=0)
    tl.store(Y+p*D+d,v,d<D)


@tr.jit
def tile_gather(X,Index,Y,B:tl.constexpr):
    d=tl.arange(0,B)
    x=tl.load(X+d)
    index=tl.load(Index+d)
    y=tl.gather(x,index,axis=0)
    tl.store(Y+d,y)
