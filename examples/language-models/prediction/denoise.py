"""Exact mask averaging versus random orders and parallel restoration."""
from itertools import combinations, permutations, product
from fractions import Fraction as F
from math import comb, factorial, log, exp
from collections import Counter


def conditional_loss(i, masked):
    # A positive binary model for the observations 1111. It depends on which
    # visible positions are known, not on their reveal order.
    score = i+1+sum(j+1 for j in range(4) if j not in masked)
    return -log(score/(score+4))


def objectives():
    n = 4
    totals = [0.]*3
    for m in range(1,n+1):
        a = factorial(m-1)*factorial(n-m)/factorial(n)
        sets = list(combinations(range(n),m))
        assert abs(a-1/(m*comb(n,m))) < 1e-14
        terms = [sum(conditional_loss(i,s) for i in s) for s in sets]
        # beta integral, uniform size, and averaging masked losses in a
        # Bernoulli draw (empty draw counted as zero), all per sequence.
        totals[0] += a*sum(terms)
        totals[1] += sum(terms)/len(sets)/m
        totals[2] += n/(n+1)*sum(terms)/len(sets)/m
        print(m,"sets",len(sets),"weight per set/token",F(1,m*len(sets)),
              "contribution %.6f" % (a*sum(terms)))
    per_order = [sum(conditional_loss(i,p[j:]) for j,i in enumerate(p))
                 for p in permutations(range(n))]
    avg = sum(per_order)/len(per_order)
    gap = avg + log(sum(exp(-z) for z in per_order)/len(per_order))
    print("integral, by size, by order, empty=zero", *(round(x,6) for x in [*totals[:2],avg,totals[2]]))
    print("order range %.6f %.6f, Jensen gap %.6f" % (min(per_order),max(per_order),gap))
    assert abs(avg-totals[0])+abs(avg-totals[1])+abs(.8*avg-totals[2])<1e-12


def restore():
    counts = Counter({"雨了":3,"雨止":1,"雪了":2})
    true = {pair:F(n,6) for pair,n in counts.items()}

    def law(i, other=None):
        rows = {p:v for p,v in true.items() if other is None or p[1-i]==other}
        return {x:sum(v for p,v in rows.items() if p[i]==x)/sum(rows.values())
                for x in sorted(set(p[i] for p in rows))}

    b,c = law(0),law(1)
    kl = sum(p*log(p/(b[x]*c[y])) for (x,y),p in true.items())
    print("KL(joint || independent) %.6f nats" % kl)
    for mode in ("parallel","left","right","random","confidence"):
        out = Counter()
        for x,y in product(b,c):
            w = b[x]*c[y]
            if mode=="parallel":
                out[x+y] += w
                continue
            # Probability of fixing the left sample first. No confidence ties here.
            left = {"left":1,"right":0,"random":F(1,2),"confidence":int(b[x]>c[y])}[mode]
            for z,p in law(1,x).items():
                out[x+z] += left*w*p
            for z,p in law(0,y).items():
                out[z+y] += (1-left)*w*p
        tv = sum(abs(out[s]-true.get(s,0)) for s in ["雨了","雨止","雪了","雪止"])/2
        assert sum(out.values())==1
        print(mode,*(f"{s}={out[s]}" for s in ["雨了","雨止","雪了","雪止"]),"TV",tv)
        if mode=="confidence":
            assert out["雨止"]==F(1,36)
        if mode in ("left","right","random"):
            assert tv==0


if __name__ == "__main__":
    objectives()
    restore()
