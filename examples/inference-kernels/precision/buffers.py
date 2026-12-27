"""Preallocate input copies, output and unpacking space independently."""
import json
import torch
from linear import encode,restore
from bench import device,measure


def run():
    env=device(3536,1600)
    x=torch.randn(512,2048,device='cuda',dtype=torch.float16)[:1]
    w=(torch.randn(6144,2048,device='cuda')/2048**.5).half()
    c,s=encode(w)
    q=(c[:,::2] | (c[:,1::2]<<4)).byte()
    codes=[(q.clone(),s.clone()) for _ in range(6)]
    temp=[torch.empty_like(w) for _ in codes]
    y=torch.empty(1,len(w),device='cuda',dtype=x.dtype)
    dense=(c.view(-1,128).half()-8)*s.reshape(-1,1)
    gold=x@dense.reshape_as(w).T
    def graph(n,b):
        def f():
            for i in range(6):
                weight=temp[i%b]
                if n:
                    a,t=codes[i%n]
                    restore[(w.numel()//1024,)](a,t,weight,128)
                else:
                    weight=w
                torch.mm(x,weight.T,out=y)
            return y.clone()  # one common copy per six calls; separate retained graph outputs
        return f
    cases={'fp16':graph(0,1)}
    for n in (1,6):
        for b in (1,6):
            f=graph(n,b)
            assert torch.equal(f(),gold)
            cases[f'code{n}_buf{b}']=f
    print(json.dumps(dict(env=env,projections=6,time=measure(cases,4))))


if __name__=='__main__':
    run()
