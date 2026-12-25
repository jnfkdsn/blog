"""Exact mass accounting and an independent sampling test of a two-token block."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import log, sqrt
from pathlib import Path
from random import Random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.speculative import sample, verify


def joint(p, q, wrong=False):
    common = tuple(map(min,p,q))
    reject = 1-sum(common)
    result = Counter()
    for i, overlap in enumerate(common):
        result[i,i] += overlap
        if reject:
            for j,v in enumerate(p):
                r = v if wrong else (v-common[j])/reject
                result[i,j] += (q[i]-overlap)*r
    assert sum(result.values()) == 1
    assert rows(result) == q
    return result


def rows(j):
    return tuple(sum(w for (a,b),w in j.items() if a==i) for i in range(1+max(x for x,_ in j)))


def columns(j):
    return rows({(b,a):w for (a,b),w in j.items()})


def race():
    # Equal residual weights: only the relative order of two i.i.d. exponentials
    # matters. Each of the two strict orders has probability 1/2.
    for reuse in (False, True):
        chosen = Counter()
        for draft_order, fresh_order in product("CD",repeat=2):
            proposed = "A" if draft_order=="C" else "B"
            fallback = draft_order if reuse else fresh_order
            chosen[proposed if proposed=="A" else fallback] += F(1,4)
        row = tuple(chosen[t] for t in "ABCD")
        assert row == ((F(1,2),0,0,F(1,2)) if reuse else (F(1,2),0,F(1,4),F(1,4)))
        print("race", "coupled" if reuse else "fresh", *(str(v) for v in row))


def exact():
    grid = [tuple(F(x,4) for x in xs) for xs in product(range(5),repeat=3) if sum(xs)==4]
    different = 0
    for p,q in product(grid,repeat=2):
        j = joint(p,q)
        assert columns(j)==p
        acc = sum(j[i,i] for i in range(3))
        assert acc==1-sum(abs(a-b) for a,b in zip(p,q))/2
        different += sum(a*b for a,b in zip(p,q)) != acc
    print("single-step pairs",len(grid)**2,"coverage differs",different)
    p,q = (F(3,4),F(1,4)),(F(1,4),F(3,4))
    print("wrong",columns(joint(p,q,True)),"correct",columns(joint(p,q)))
    # Fix root p,q. Vary both conditional Bernoulli rows of both models.
    grid = [(F(a,4),1-F(a,4)) for a in range(5)]
    def evolve(rows_p, rows_q, stale):
        out = Counter()
        for (draft,first),w in joint(p,q).items():
            # A first rejection ends this round. A new target-only call is exact.
            if draft==first:
                second = columns(joint(rows_p[first],rows_q[draft]))
            else:
                second = rows_p[draft if stale else first]
            for b,m in enumerate(second):
                out[first,b] += w*m
        return out
    errors = 0
    for a,b,c,d in product(grid,repeat=4):
        truth = {(i,k):p[i]*(a,b)[i][k] for i,k in product(range(2),repeat=2)}
        assert evolve((a,b),(c,d),False)==truth
        errors += evolve((a,b),(c,d),True)!=truth
    print("conditional pairs",len(grid)**4,"stale branch failures",errors)


# Rows depend on the committed history. 2 is EOS. Include zero probabilities.
def target(h):
    return ({0:.75,1:.25} if not h else
            {0:.25,1:.5,2:.25} if h[-1]==0 else {0:.5,2:.5})


def proposal(h):
    return {0:.25,1:.75} if len(h)%2==0 else {1:.75,2:.25}


def trial(draft_rng, verifier_rng):
    h = ()
    while len(h)<3 and (not h or h[-1]!=2):
        q,p,d = [],[],[]
        for i in range(min(2,3-len(h))):
            prefix = h+tuple(d)
            q.append(proposal(prefix))
            p.append(target(prefix))
            d.append(sample(q[-1],draft_rng))
            if d[-1]==2:
                break
        # A row after a proposed EOS is materialized, never used.
        p.append(target(h+tuple(d)))
        h += verify(d,p,3-len(h),2,proposal=q,rng=verifier_rng).tokens
    return h


def law(h=(),weight=1.):
    if len(h)==3 or h and h[-1]==2:
        yield h,weight
    else:
        for x,p in target(h).items():
            yield from law(h+(x,),weight*p)


if __name__=="__main__":
    exact()
    race()
    observed = Counter()
    gen,verify_rng = Random(127),Random(139)
    n = 80000
    for _ in range(n):
        observed[trial(gen,verify_rng)] += 1
    oracle = dict(law())
    assert set(observed)<=oracle.keys() and sum(oracle.values())==1
    worst = max(abs(observed[k]/n-p) for k,p in oracle.items())
    bound = sqrt(log(2*len(oracle)/.01)/(2*n))
    print("trajectories",n,"outcomes",len(oracle),"max error",round(worst,7),"bound",round(bound,7))
    for k,p in oracle.items():
        print(k,p,observed[k])
    assert worst < bound
