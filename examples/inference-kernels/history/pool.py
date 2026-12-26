"""Isolate the non-overlapping pool. Compare two state layouts over a complete group."""
import json

import torch
import triton
import triton.language as tl

from timing import device, measure


@triton.jit
def _pool(X, State, Out, position, R: tl.constexpr, STREAM: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)*64+tl.arange(0,64)
    src = X + (position*tl.num_programs(0)+b)*1024 + d
    v = tl.load(src)
    s = tl.load(src+512)
    if STREAM:
        state = State+b*1536+d
        if position == 0:
            m = s
            z = tl.full((64,),1.,tl.float32)
            n = v
        else:
            old = tl.load(state)
            m = tl.maximum(old,s)
            a = tl.exp(old-m)
            w = tl.exp(s-m)
            z = a*tl.load(state+512)+w
            n = a*tl.load(state+1024)+v*w
        if position == R-1:
            tl.store(Out+b*512+d,n/z)
        else:
            tl.store(state,m)
            tl.store(state+512,z)
            tl.store(state+1024,n)
    else:
        # Eight channel tiles per stream. The closing row stays in registers.
        state = State + b*(R-1)*1024
        if position != R-1:
            dst = state+position*1024+d
            tl.store(dst,v)
            tl.store(dst+512,s)
        else:
            i = tl.arange(0,R)
            ptr = state+i[:,None]*1024+d[None,:]
            gate = tl.load(ptr+512,i[:,None]<R-1,0.)
            val = tl.load(ptr,i[:,None]<R-1,0.)
            gate = tl.where(i[:,None]==R-1,s[None,:],gate)
            val = tl.where(i[:,None]==R-1,v[None,:],val)
            weight = tl.exp(gate-tl.max(gate,0)[None,:])
            tl.store(Out+b*512+d,tl.sum(weight*val,0)/tl.sum(weight,0))


def run(x, stream):
    r,b,_ = x.shape
    words = (3 if stream else 2*(r-1))*512
    state = torch.empty((b,words), device='cuda')
    y = torch.empty((b,512),device='cuda')
    def complete():
        for j in range(r):
            _pool[(b,8)](x,state,y,j,r,stream,num_warps=4)
        return y
    return complete


if __name__=='__main__':
    torch.manual_seed(23)
    rec = dict(device=device(1500), triton=triton.__version__)
    for ratio in [4,128]:
        x = torch.randn((ratio,64,1024),device='cuda')
        values, score = x.double().chunk(2,dim=-1)
        target = (values*score.softmax(0)).sum(0)
        cases = {'store':run(x,False),'stream':run(x,True)}
        times = measure(cases,repeat=6)
        for key,f in cases.items():
            err = (f()-target).abs().max().item()
            assert err < 5e-6
            times[key]['max_error'] = err
        rec[ratio] = times
    print(json.dumps(rec,indent=2))
