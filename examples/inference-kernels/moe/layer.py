"""Controlled top-2 routing, two BF16 grouped GEMMs, SwiGLU and weighted combine.
All indices stay on the GPU. No host read of the number of live blocks in timed code."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import vllm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from schedule import CASES
from route import place
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'history'))
from timing import device, measure


@triton.jit
def count_routes(ID, C, R:tl.constexpr):
    r = tl.program_id(0)*128 + tl.arange(0,128)
    e = tl.load(ID+r,r<R,0)
    tl.atomic_add(C+e,1,r<R,sem='relaxed')


@triton.jit
def prefix(C, NEXT, TOTAL):
    e = tl.arange(0,16)
    a = (tl.load(C+e)+15)//16*16
    tl.store(NEXT+e,tl.cumsum(a,0)-a)
    tl.store(TOTAL,tl.sum(a,0))


@triton.jit
def scatter(ID, NEXT, ORDER, INV, EX, R:tl.constexpr):
    r = tl.program_id(0)*128 + tl.arange(0,128)
    e = tl.load(ID+r,r<R,0)
    p = tl.atomic_add(NEXT+e,1,r<R,sem='relaxed')
    tl.store(ORDER+p,r,r<R)
    tl.store(INV+r,p,r<R)
    tl.store(EX+p//16,e,(r<R)&(p%16==0))


def plan(ids):
    r = ids.numel()
    cap = r+16*15
    buf = lambda n: torch.empty(n,device='cuda',dtype=torch.int32)
    count, cursor, used = buf(16).zero_(), buf(16), buf(1)
    order, inv, ex = buf(cap).fill_(r), buf(r), buf(triton.cdiv(cap,16))
    grid = (triton.cdiv(r,128),)
    count_routes[grid](ids,count,r)
    prefix[(1,)](count,cursor,used)
    scatter[grid](ids,cursor,order,inv,ex,r)
    return order,inv,ex,used


@triton.jit
def gemm(X,W,ORDER,EX,USED,Y,R:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
         DIV:tl.constexpr,PACK:tl.constexpr):
    m = tl.program_id(0)
    if m*16 >= tl.load(USED):
        return
    p = m*16+tl.arange(0,16)
    n = tl.program_id(1)*64+tl.arange(0,64)
    e = tl.load(EX+m)
    if PACK:
        row = p
    else:
        row = tl.load(ORDER+p)
    acc = tl.zeros([16,64],tl.float32)
    for g in range(K//64):
        k = g*64+tl.arange(0,64)
        a = tl.load(X+(row[:,None]//DIV)*K+k[None,:],row[:,None]<R,0.)
        b = tl.load(W+(e*N+n[None,:])*K+k[:,None])
        acc += tl.dot(a,b)
    tl.store(Y+row[:,None]*N+n[None,:],acc,row[:,None]<R)


def mul(x,w,route,pack,first):
    order,inv,ex,used = route
    n,k = w.shape[1:]
    r = order.numel() if pack else inv.numel()
    y = x.new_empty((r,n))
    if pack:
        y.zero_()  # unused capacity will be read by the pointwise operator
    gemm[(ex.numel(),n//64)](x,w,order,ex,used,y,r,k,n,2 if first and not pack else 1,pack)
    return y


def pack_rows(x,route):
    order = route[0]
    return x.index_select(0,(order//2).clamp_max(x.size(0)-1))


def activate(z):
    g,u = z.chunk(2,dim=1)
    return F.silu(g)*u


def combine(y,weights):
    return (y.view(-1,2,512).float()*weights[:,:,None]).sum(1)


def make_rows(hist):
    # Circular pairing for max(count) <= T, so no row chooses one expert twice.
    seq = [e for e,m in enumerate(hist) for _ in range(m)]
    ids = torch.tensor(seq,device='cuda').view(2,-1).T.contiguous()
    assert torch.all(ids[:,0]!=ids[:,1])
    x = torch.randn(len(ids),512,device='cuda',dtype=torch.bfloat16)
    x[:,:16] = 0
    x.scatter_(1,ids[:,:1],3.)
    x.scatter_(1,ids[:,1:],2.)
    return x,ids


def evaluate(hist,router,w1,w2):
    x, desired = make_rows(hist)
    def gate():
        top,idx = F.linear(x,router).float().topk(2)
        return top.softmax(-1), idx.int()
    weights, ids = gate()
    assert torch.equal(ids,desired)
    layout = plan(ids)
    order,inv,ex,used = layout
    length = used.item()
    count,base,*_ = place(ids.tolist(),16,16)
    assert hist==count and base[-1]==length
    assert torch.equal(order[inv],torch.arange(ids.numel(),device='cuda'))
    assert torch.equal(ex[inv//16],ids.flatten())
    ref_ids,ref_ex,ref_used = moe_align_block_size(ids,16,16)
    assert ref_used.item()==length
    for a,b in zip(base,base[1:]):
        assert torch.equal(order[a:b].sort().values,ref_ids[a:b].sort().values)
    assert torch.equal(ex[:length//16],ref_ex[:length//16])

    def expert_branch(packed):
        a,idx = gate()
        route = plan(idx)
        inp = pack_rows(x,route) if packed else x
        z = activate(mul(inp,w1,route,packed,True))
        d = mul(z,w2,route,packed,False)
        return combine(d.index_select(0,route[1]) if packed else d,a)

    def library():
        a,idx = gate()
        return fused_experts(x,w1,w2,a,idx)
    ref = torch.empty(ids.numel(),512,device='cuda')
    for e in range(16):
        r = torch.where(ids.flatten()==e)[0]
        if len(r):
            ref[r] = F.linear(activate(F.linear(x[r//2].float(),w1[e].float())),w2[e].float())
    target = combine(ref,weights)
    def error(y):
        return ((y-target).norm()/target.norm()).item()
    outputs = [expert_branch(False),expert_branch(True),library().float()]
    torch.testing.assert_close(outputs[0],outputs[1],rtol=0,atol=0)
    errs = [error(y) for y in outputs]
    assert max(errs)<.015
    first = mul(x,w1,layout,False,True)
    mid = activate(first)
    last = mul(mid,w2,layout,False,False)
    dense = mul(activate(mul(pack_rows(x,layout),w1,layout,True,True)),w2,layout,True,False)
    def aligned():
        # The allocation beyond used is deliberately unspecified.
        return plan(ids)[3]
    funcs = dict(gate=gate,plan=aligned,gather=lambda:pack_rows(x,layout),
                 up=lambda:mul(x,w1,layout,False,True),swiglu=lambda:activate(first),
                 down=lambda:mul(mid,w2,layout,False,False),
                 restore=lambda:dense.index_select(0,inv),combine=lambda:combine(last,weights),
                 direct=lambda:expert_branch(False),packed=lambda:expert_branch(True),library=library)
    return dict(hist=hist,used=length,capacity=len(order),rel=errs), funcs


if __name__=='__main__':
    env = device(1400)
    torch.manual_seed(1705)
    router = torch.eye(16,512,device='cuda',dtype=torch.bfloat16)
    w1,w2 = [(torch.randn(16,512,k,device='cuda')/k**.5).bfloat16() for k in (512,256)]
    data, cases = {}, {}
    for name,hist in dict(tiny=[1]*8+[0]*8, **CASES, large=[128]*16).items():
        data[name],f = evaluate(hist,router,w1,w2)
        cases.update({name+'-'+k:v for k,v in f.items()})
    times = measure(cases,repeat=8)
    for name in data:
        data[name]['time'] = {k:times[name+'-'+k] for k in f}
    print(json.dumps(dict(env=env,triton=triton.__version__,vllm=vllm.__version__,data=data)))
