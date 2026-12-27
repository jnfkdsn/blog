"""Frozen CPU forecast for ordinary one-row queries, page size 16 and 24 SMs."""
from math import ceil
import json

CASES = dict(short=[385]+[33]*5, equal=[641]*6, few=[3841,41],
             middle=[5127,19,48,77,33,51], long=[10247,19,48,77,33,51],
             edge=[17,24,7169,66,36,34,74], twice=[3041,3217,19,17,18,70])


def choose(pages):
    # Only a single long request, with bounded overhead for the neighbours.
    if 6 <= len(pages) <= 8 and 129 <= max(pages) <= 1024 and sorted(pages)[-2] <= 8:
        return ceil(max(pages)/6)
    return None


def native(pages):
    lo, hi = 8,max(pages)
    while lo<hi:
        mid = (lo+hi)//2
        if sum(ceil(p/mid) for p in pages)>6:
            lo = mid+1
        else:
            hi = mid
    return lo if lo<max(pages) else None


def predict():
    out = {}
    for name,ns in CASES.items():
        p = [ceil(t/16) for t in ns]
        a,w = native(p),choose(p)
        b = w or a
        tasks = lambda u: sum(ceil(x/u) for x in p) if u else len(p)
        out[name] = dict(lengths=ns,pages=p,native=a,trial=b,tasks=[tasks(a),tasks(b)],
                         hot="same" if not w else ("tail" if sum(ns)*4096<32*2**20 else "traffic"))
    return out


if __name__=="__main__":
    print(json.dumps(predict(),indent=2))
