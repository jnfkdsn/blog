"""A strict row consumer and the dependence that a shape test misses."""
from itertools import product
from math import exp, isfinite
from struct import pack


def ordered(values):
    acc = 0.
    for x in values:
        acc += x
    return acc


def scores(x, w, b):
    for j,bias in enumerate(b):
        yield ordered(v*row[j] for v,row in zip(x,w,strict=True))+bias


def softmax(row):
    top = max(row)
    terms = [exp(z-top) for z in row]
    total = ordered(terms)
    return [a/total for a in terms]


def execute(z, keep, width=4):
    if not z or not all(isfinite(v) for v in z) or width<1:
        raise ValueError("nonempty finite scores and a positive tile size required")
    # The small library has an exact row contract but one output, up to width 4.
    if len(z)<=width and not keep:
        return "library model", [softmax(z)]
    return "generic", [softmax(z),z.copy()] if keep else [softmax(z)]


def in_place(z,keep):
    # This list is the private output being built. The caller sees it at return.
    p = z.copy()
    m = max(p)
    total = 0.
    for j,v in enumerate(p):
        p[j] = exp(v-m)
        total += p[j]
    for j in range(len(p)):
        p[j] /= total
    return [p,z.copy()] if keep else [p]


def winner(n, read, capacity):
    # read(j) must give a stable score. The caller grants one or two traversals.
    if n<1 or capacity<0:
        raise ValueError("invalid row")
    best, at, saved = -float("inf"), 0, []
    for j in range(n):
        v = read(j)
        if not isfinite(v):
            raise ValueError("nonfinite score")
        if v>best:
            best, at = v,j
        if j<capacity:
            saved.append(v)
    den = ordered(exp((saved[j] if j<len(saved) else read(j))-best) for j in range(n))
    return at, 1./den


def demo():
    for tail in (0.,2.):
        z = list(scores([1.],[[0.,tail]],[0.,0.]))
        print(z,softmax(z),"independent tiles",softmax(z[:1])+softmax(z[1:]))
    a = exp(-37.)
    print("denominator", (1.+a)+a, 1.+(a+a))
    z = [-5.,-3.,-2.,-1.]
    m, den = z[0], 1.
    for v in z[1:]:
        new = max(v,m)
        den = den*exp(m-new) + exp(v-new)
        m = new
    print(z,"ordered vs online",max(softmax(z)),1./den)
    count = 0
    for n in range(1,7):
        for items in product((-2.,0.,3.),repeat=n):
            z = list(items)
            p = softmax(z)
            for keep in (False,True):
                route, result = execute(z,keep)
                assert result==in_place(z,keep)
                assert result[0]==p and (route=="generic")==bool(keep or n>4)
                if keep:
                    assert result[1]==z
                    result[0][0]=999.
                    assert result[1]==z
            for capacity in (0,n//2,n):
                reads = []
                def read(j):
                    reads.append(j)
                    return z[j]
                i,q = winner(n,read,capacity)
                assert i==z.index(max(z)) and pack("d",q)==pack("d",p[i])
                assert reads==list(range(n))+list(range(capacity,n))
            count += 1
    print(count,"finite rows, two output modes and three storage budgets")
    for capacity in (0,2,4):
        seen = set()
        def once(j):
            if j in seen:
                raise ValueError(f"consumed score {j}")
            seen.add(j)
            return [0.,2.,2.,-1.][j]
        try:
            print("one-shot",capacity,winner(4,once,capacity))
        except ValueError as e:
            print("one-shot",capacity,e)


if __name__=="__main__":
    demo()
