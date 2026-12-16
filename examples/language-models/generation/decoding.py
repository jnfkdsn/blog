"""Enumerate a terminating language. All scores include EOS ("止")."""
from math import exp, log, fsum, isclose
from collections import Counter
from random import Random

TREE = {"": {"甲": .50, "乙": .30, "止": .20},
        "甲": {"止": .42, "乙": .33, "甲": .25},
        "乙": {"止": .90, "甲": .10},
        "甲甲": {"止": 1.}, "甲乙": {"止": 1.}, "乙甲": {"止": 1.}}


def distribution(row, temperature=1., k=None, mass=1.):
    if temperature <= 0 or not 0 < mass <= 1 or (k is not None and k < 1):
        raise ValueError("invalid sampler")
    # Stable order on ties. Missing choices have zero probability.
    order = sorted(row, key=row.get, reverse=True)
    # Keep the supplied probabilities exact at T=1, especially at a cutoff.
    if temperature == 1:
        w = [row[a] for a in order]
    else:
        w = [exp((log(row[a])-log(row[order[0]]))/temperature) for a in order]
    if k is not None:
        order, w = order[:k], w[:k]
    if mass < 1:
        threshold = mass*fsum(w)
        end = next(i for i in range(1,len(w)+1) if fsum(w[:i]) >= threshold)
        order, w = order[:end], w[:end]
    return {a: v/fsum(w) for a,v in zip(order,w)}


def paths(p="", prob=1., **options):
    if p.endswith("止"):
        yield p, prob
        return
    for a,q in distribution(TREE[p], **options).items():
        yield from paths(p+a, prob*q, **options)


def sample(rng, **options):
    prefix = ""
    while not prefix.endswith("止"):
        u = rng.random()
        cdf = 0.
        for a,p in distribution(TREE[prefix], **options).items():
            cdf += p
            if u < cdf:
                break
        prefix += a
    return prefix


def beam(width, tree=TREE):
    # A completed hypothesis keeps its score and occupies a slot.
    pool = [("", 0.)]
    while not all(y.endswith("止") for y,_ in pool):
        candidates = []
        for y,s in pool:
            if y.endswith("止"):
                candidates.append((y,s))
            else:
                candidates.extend((y+a, s+log(p)) for a,p in tree[y].items())
        pool = sorted(candidates, key=lambda item: -item[1])[:width]
        print("beam", width, [(y,round(exp(s),5)) for y,s in pool])
        done = [(s,y) for y,s in pool if y.endswith("止")]
        pending = [s for y,s in pool if not y.endswith("止")]
        if done and done[0][0] >= max(pending, default=-float("inf")):
            return done[0][1]  # tied candidates keep their insertion order


def main():
    assert list(distribution(TREE[""],mass=.8)) == ["甲","乙"]
    assert list(distribution(TREE[""],mass=.800001)) == ["甲","乙","止"]
    for t in (.5, 1., 2.):
        print("T",t,distribution(TREE[""], t), "p=.74", distribution(TREE[""],t,mass=.74))
    p = dict(paths())
    q = dict(paths(mass=.74))
    k = dict(paths(k=2))
    assert all(isclose(fsum(row.values()),1) for row in (p,q,k))
    assert isclose(q["甲止"], .35) and isclose(q["甲乙止"], .275) and isclose(q["乙止"], .375)
    print("k=2", k)
    rng = Random(23)
    counts = Counter(sample(rng,mass=.74) for _ in range(20000))
    print("path p normalized q samples")
    for path,v in p.items():
        print(path, round(v,6),round(v**(1/len(path)),6),round(q.get(path,0),6),counts[path])
    print("local vs global", q["乙止"],p["乙止"]/sum(p[s] for s in q))
    assert beam(1) == "甲止"
    assert beam(2) == max(p,key=p.get) == "乙止"
    assert max(p,key=lambda y: log(p[y])/len(y)) == "甲乙止"
    tie = {"": {"乙": .5, "甲": .5}, "乙": {"止": 1.}, "甲": {"止": 1.}}
    print("tie check")
    assert beam(2,tie) == "乙止"


if __name__ == "__main__":
    main()
