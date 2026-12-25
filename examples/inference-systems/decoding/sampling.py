"""One concrete order for masking, temperature, top-k and nucleus sampling."""
from math import log,exp,fsum,sqrt,isfinite
from random import Random
from collections import Counter
from bisect import bisect_left


def select(scores, allowed, temperature, k, p):
    if not (0 < temperature < float('inf') and type(k) is int and k >= 1 and 0 < p <= 1):
        raise ValueError("invalid parameters")
    allowed = set(allowed)
    if not allowed or not all(0<=i<len(scores) and isfinite(scores[i]) for i in allowed):
        raise ValueError("missing or invalid candidate")
    order = sorted(allowed, key=lambda i:(-scores[i], i))[:k]
    weights = [exp((scores[i]-scores[order[0]])/temperature) for i in order]
    if p < 1:
        target = fsum(weights)*p
        # Compare stable sums even close to the boundary. Avoid summing every prefix.
        end = 1 + bisect_left(range(1,len(weights)+1), target,
                              key=lambda n: fsum(weights[:n]))
        weights = weights[:end]
    total = fsum(weights)
    return {i:w/total for i,w in zip(order,weights) if w>0}


def draw(dist, u):
    if not 0 <= u < 1 or not dist:
        raise ValueError("invalid draw")
    acc = 0
    for i,w in dist.items():
        acc += w
        if u < acc:
            return i
    return next(reversed(dist))  # last-bit roundoff in a normalized distribution


def test(seed, n, actual, target):
    gen = Random(seed)
    trials = Counter(draw(actual,gen.random()) for _ in range(n))
    diff = max(abs(trials[i]/n-target[i]) for i in target)
    radius = sqrt(log(2*len(target)/.05)/(2*n))
    print(n,sorted(trials.items()),'max',round(diff,5),'radius',round(radius,5),
          'reject',diff>radius)


if __name__=='__main__':
    z = [log(x) for x in (6,3,1)]
    for temp,k in [(1,3),(.5,3),(2,3),(1,2)]:
        print(temp,k,select(z,range(3),temp,k,.75))
    print("mask first",select(z,[1,2],1,3,.75))
    print('p first',select(z,range(3),1,3,.65))
    print('k first',select(z,range(3),1,2,.65))
    print("ties",select([0,0,0], [2,1,0],1,2,1))
    try:
        select(z,[],1,3,.75)
    except ValueError:
        print('empty: rejected')
    else:
        raise AssertionError
    truth = {'A0':1/8,'A1':3/8,'B0':3/8,'B1':1/8}
    wrong = {k:.25 for k in truth}
    for dist in [truth,wrong]:
        for n in [64,4096]:
            test(1,n,dist,truth)

# In this tiny tree, draw the first letter then the digit conditionally.
    # Reorder requests, then compare a shared generator with separate streams.
    def replay(order,shared):
        common=Random(1)
        streams={key:Random(k+1) for k,key in enumerate('XY')}
        samples={'X':'','Y':''}
        for key in order:
            prefix=samples[key]
            row={'':{'A':.5,'B':.5},'A':{'0':.25,'1':.75},'B':{'0':.75,'1':.25}}[prefix]
            rng=common if shared else streams[key]
            samples[key]+=draw(row,rng.random())
        return samples
    for shared in [True,False]:
        x,y=(replay(order,shared) for order in ('XYXY','YXYX'))
        assert (x!=y)==shared
        print('shared',shared,x,y)
