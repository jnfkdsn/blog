"""Concrete array properties, not abstract interpretation of unknown programs."""
from math import gcd
from functools import reduce

def properties(v):
    n=len(v);c=1
    k=1
    while k<=n:
        if n%k==0 and all(v[b+j]==v[b]+j for b in range(0,n,k) for j in range(k)): c=k
        k*=2
    g=reduce(gcd,(abs(v[b]) for b in range(0,n,c)),0)
    div=(g & -g) if g else 'unbounded for this concrete array'
    return dict(values=v,contiguity=c,group_bases=v[::c],divisibility=div)
if __name__=='__main__':
    for pid in [0,1,3]:
        for name,v in [('8pid+j',[8*pid+j for j in range(8)]),
                       ('8pid+j+1',[8*pid+j+1 for j in range(8)]),
                       ('8pid+2j',[8*pid+2*j for j in range(8)])]:
            print(pid,name,properties(v))
    assert properties(list(range(8)))['contiguity']==8
    assert properties(list(range(1,9)))['divisibility']==1
    assert properties(list(range(0,16,2)))['contiguity']==1
