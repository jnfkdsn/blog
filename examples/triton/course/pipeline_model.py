"""Logical issue/wait/use schedule with two reusable slots; no GPU timing."""
import argparse

def trace(n,slots=2):
    live={}
    for t in range(min(n,slots)):
        live[t%slots]=t;print('prefetch',t,'→ slot',t%slots)
    for t in range(n):
        s=t%slots;assert live[s]==t
        print('wait data',t,'consume slot',s,'wait consumer completion')
        del live[s]
        future=t+slots
        if future<n:
            assert s not in live
            live[s]=future;print('prefetch',future,'→ slot',s)
    assert not live
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--iterations',type=int,default=5)
    a=p.parse_args();assert a.iterations>=0;trace(a.iterations)
