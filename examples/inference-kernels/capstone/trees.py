"""A contention demonstration. Padding and the order of operands are fixed in the two-pass case."""
from collections import Counter
import triton
import triton.language as tl
from fixture import torch, preflight, save, sample, graph, median


@triton.jit
def _sum(X, Out, B:tl.constexpr, ATOM:tl.constexpr):
    b = tl.program_id(0)
    v = tl.load(X + b*B + tl.arange(0,B))
    u = tl.sum(v,0)
    if ATOM:
        tl.atomic_add(Out, u, sem="relaxed")
    else:
        tl.store(Out+b,u)


def run():
    # Each block contributes exactly one nonzero number to a scalar.
    n,b = 4096,256
    x = torch.zeros((n,b),device="cuda")
    x[:,0] = torch.tensor([2**24,1,-(2**24),1],device="cuda").repeat(n//4)
    scratch = torch.empty(n,device="cuda")
    out = torch.empty(1,device="cuda")
    def atom():
        out.zero_()
        _sum[(n,)](x,out,b,True)
        return out
    def tree():
        _sum[(n,)](x,scratch,b,False)
        _sum[(1,)](scratch,out,n,False)
        return out
    paths = dict(atom=atom, tree=tree)
    hist = {k:Counter(int(f().item()) for _ in range(256)) for k,f in paths.items()}
    assert len(hist["tree"])==1
    t = sample({k:graph(f) for k,f in paths.items()})
    print(len(hist["atom"]),hist["tree"],{k:median(v) for k,v in t.items()})
    save("trees",hist=hist,us=t,exact=int(x.double().sum().item()),triton=triton.__version__)


if __name__ == "__main__":
    preflight()
    run()
