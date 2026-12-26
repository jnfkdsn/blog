"""Finite shape experiment: exact input points, one summarization at the join."""
from collections import defaultdict
from itertools import product
from math import gcd

CASES = {"A": ((8,1),(4,4)), "B": ((8,1),(4,4),(8,4)), "C": ((9,1),(5,5))}
MODES = ("box","columns","difference","hull","points")


def legal(pt):
    n,p = pt
    return p == 1 or p == n


def segment(a,b):
    dx,dy = b[0]-a[0],b[1]-a[1]
    d = gcd(dx,dy)
    if not d:
        return {a}
    return {(a[0]+i*(dx//d), a[1]+i*(dy//d)) for i in range(d+1)}


def area(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def inside(a,b,c,p):
    if area(a,b,c) == 0:
        return p in (segment(a,b)|segment(b,c)|segment(c,a))
    s = (area(a,b,p), area(b,c,p), area(c,a,p))
    return min(s)>=0 or max(s)<=0


def cover(seq, mode):
    """Enumerate the integer points of small covers (at most three distinct vertices)."""
    pts = set(seq)
    if mode not in MODES:
        raise ValueError(mode)
    if not pts or mode=="points":
        return pts
    ns,ps = zip(*pts)
    if mode=="columns":
        return set(product(ns,ps))
    box = set(product(range(min(ns),max(ns)+1),range(min(ps),max(ps)+1)))
    if mode=="box":
        return box
    if mode=="difference":
        ds = [n-p for n,p in pts]
        return {(n,p) for n,p in box if min(ds)<=n-p<=max(ds)}
    if len(pts)==1:
        return pts
    if len(pts)==2:
        return segment(*pts)
    if len(pts)>3:
        raise ValueError("this illustration only supports up to three vertices")
    return {x for x in box if inside(*pts,x)}


def summary(points, mode, key):
    groups = defaultdict(list)
    for i,p in enumerate(points):
        groups[key(i,p)].append(p)
    outputs = set()
    for part in groups.values():
        outputs.update(cover(part,mode))
    return len(groups), len(outputs), sorted(p for p in outputs if not legal(p))


def choices():
    for i in range(4):
        yield (8+2*i,1) if i%2==0 else (4,4)


if __name__=="__main__":
    for name,points in CASES.items():
        print(name, points)
        for mode in MODES:
            n,size,bad = summary(points,mode,lambda i,p: 0)
            print(mode, size, "violations",len(bad),"real",sorted(set(points)&set(bad)))
    stream = list(choices())
    print("loop", stream)
    for title,key in [("one",lambda i,p:0), ("early/late",lambda i,p:i//2),
                      ("parity",lambda i,p:i%2), ("each",lambda i,p:i)]:
        for mode in ("box","hull"):
            n,size,bad = summary(stream,mode,key)
            print(title,mode,n,"parts",size,"pairs",len(bad),"violations")
