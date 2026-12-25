"""Alternative proposals and verification rules, using exact probabilities."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from math import exp


def residual(p,q):
    deficit={i:max(0,m-q.get(i,0)) for i,m in p.items()}
    return {i:m/sum(deficit.values()) for i,m in deficit.items() if m}


def verify_siblings(p,q):
    # Sample the first candidate, then a second without replacement.
    out=Counter()
    stage=Counter()
    for x,u in q.items():
        if not u:
            continue
        a=min(u,p[x])
        out[x]+=a
        stage[1]+=a
        if a==u:
            continue
        left=residual(p,q)
        second={i:v/(1-u) for i,v in q.items() if i!=x and v}
        if not second:
            for y,v in left.items():
                out[y]+=(u-a)*v
                stage[3]+=(u-a)*v
            continue
        for y,v in second.items():
            keep=min(v,left.get(y,0))
            out[y]+=(u-a)*keep
            stage[2]+=(u-a)*keep
            if v>keep:
                for z,w in residual(left,second).items():
                    step=(u-a)*(v-keep)*w
                    out[z]+=step
                    stage[3]+=step
    assert all(out[k]==p[k] for k in p) and sum(stage.values())==1
    return dict(sorted(stage.items()))


def multi():
    grid=[{i:F(x,4) for i,x in enumerate(xs)}
          for xs in product(range(5),repeat=3) if sum(xs)==4]
    for p,q in product(grid,repeat=2):
        verify_siblings(p,q)
    p={0:F(1,4),1:F(1,4),2:F(1,2)}
    q={0:F(1,2),1:F(1,4),2:F(1,4)}
    print("225 pairs; stage 1, stage 2, final repair",verify_siblings(p,q))
    # Wrong: condition q on the first rejection but keep p instead of the residual.
    wrong={i:min(p[i],q[i])+F(1,4)*p[i] for i in p}
    assert sum(wrong.values())==1 and wrong!=p
    print("wrong second target",wrong)


def factors():
    # A mixture of persistent and switching binary sequences.
    true={(a,b): F(3 if a==b else 1,8) for a,b in product(range(2),repeat=2)}
    independent={k:F(1,4) for k in true}
    assert all(sum(w for k,w in true.items() if k[i]==0)==F(1,2) for i in [0,1])
    print("same marginals, diagonal",true[0,0]+true[1,1],independent[0,0]+independent[1,1])
    # Two representations with the same last token, but different earlier tokens.
    # A pure Markov correction cannot distinguish these histories at fixed context.
    for flip in (False,True):
        p={(a,b,c):v*(F(3,4) if (a^flip)==c else F(1,4)) for (a,b),v in true.items() for c in [0,1]}
        def next0(a):
            return p[a,0,0]/true[a,0]
        print("P(0|00), P(0|10)",next0(0),next0(1))
    # Equal base scores. A rank-one correction rewards repeating the last choice.
    from math import log
    for x in (-1,1):
        scores=[x*y*log(3)/2 for y in (-1,1)]
        print("previous",int(x>0),"Markov", [round(exp(t)/sum(map(exp,scores)),4) for t in scores])


def mappings():
    # A toy cross-tokenizer map. The two draft spellings of 'ab' have distinct IDs.
    paths={("ab",):F(1,4),("a","b"):F(1,2),("c",):F(1,4)}
    q=Counter()
    for row,w in paths.items():
        q["".join(row)]+=w
    p={"ab":F(1,2),"c":F(1,2)}
    assert q["ab"]==F(3,4)
    print("proposal after mapping",dict(q),"mean acceptance",sum(min(q[t],p[t]) for t in p))
    print("one spelling as denominator would keep ab with probability",min(1,p['ab']/paths['ab',]))
    # A maps successfully, B maps to an empty candidate. Target is uniform.
    half=F(1,2)
    def delivered(denominator):
        return half*min(1,half/denominator)+half*half
    assert delivered(1)==half and delivered(half)==F(3,4)
    print("empty mapping, correct vs missing normalization",delivered(1),delivered(half))


def block():
    # Only for this two-position law. B always continues with B.
    draft={"AA":F(1,4),"AB":F(1,2),"BB":F(1,4)}
    truth={"AA":F(1,4),"BB":F(3,4)}
    first=F(1,3)  # standard acceptance given draft A
    one=Counter()
    two=Counter()
    hits=Counter()
    for word,w in draft.items():
        one["AA"]+=w*first if word[0]=="A" else 0
        one["BB"]+=w*(1-first) if word[0]=="A" else w
        two["AA" if word=="AA" else "BB"]+=w
        hits["step"]+=w*(2 if word=="BB" else first*(1+(word=="AA")))
        hits["block"]+=w*2*(word!="AB")
    assert one==two==truth
    print("two-step law",dict(two),"mean accepted",dict(hits))


if __name__=="__main__":
    block()
    multi()
    factors()
    mappings()
