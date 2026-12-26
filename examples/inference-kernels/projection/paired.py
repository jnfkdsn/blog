"""Isolate the 33-row pipeline comparison. Record both possible orders."""
from common import torch, save, statistics
from multiply import Product

@torch.inference_mode()
def repeat():
    torch.manual_seed(411)
    m,n,k=33,4096,2048
    x,w=[(torch.randn((rows,k),device='cuda')*k**(-.25)).half() for rows in [m,n]]
    a,b=[Product(key,x,w) for key in ('one','two')]
    stamps=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for event in stamps:
        event.record()
    for f in (a,b,b,a):
        f(64)
    assert torch.equal(a.y,b.y)
    ref=(x.double()@w.double().T).float()
    error=(a.y-ref).abs().max().item()
    assert error<.001
    torch.cuda.synchronize()
    for count in (16,96):
        records=[]
        for i in range(20):
            order='ABBA' if i%2==0 else 'BAAB'
            stamps[0].record()
            for j,label in enumerate(order):
                (a if label=='A' else b)(count)
                stamps[j+1].record()
            stamps[-1].synchronize()
            us=[round(l.elapsed_time(r)*1000/count,4) for l,r in zip(stamps,stamps[1:])]
            diff=sum(v*(1 if name=='A' else -1) for name,v in zip(order,us))/2
            records.append(dict(order=order,means=us,a_minus_b=round(diff,5)))
        yield dict(count=count,groups=records,error=error)

if __name__=='__main__':
    # Independent processes start from the same controlled data.
    import sys
    trial=int(sys.argv[1]) if sys.argv[1:] else 1
    runs=list(repeat())
    save('pair'+str(trial),shape=[33,4096,2048],runs=runs)
    for case in runs:
        d=[r['a_minus_b'] for r in case['groups']]
        print(case['count'],statistics.median(d),sum(v>0 for v in d),min(d),max(d))
