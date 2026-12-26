"""Small finite semantics. Known bits always denote a nonempty set of words."""
from dataclasses import dataclass
from itertools import product


def run(limit, model, width=8):
    """While i < limit (unsigned for words), add four, starting at zero."""
    if type(width) is not int or width < 1 or type(limit) is not int or not 0<=limit<1<<width:
        raise ValueError("limit must fit in a word")
    if model not in ("integer","checked","wrap"):
        raise ValueError(model)
    seen = set()
    i = 0
    while i < limit:
        if i in seen:
            return "repeat", i, len(seen)
        seen.add(i)
        if model == "checked" and i+4 >= 1<<width:
            return "overflow", i, len(seen)
        i += 4
        if model=="wrap":
            i %= 1<<width
    return "exit", i, len(seen)


@dataclass(frozen=True)
class Bits:
    zero: int
    one: int
    width: int = 4

    def __post_init__(self):
        if any(type(n) is not int for n in (self.width,self.zero,self.one)) or self.width<=0:
            raise ValueError("invalid bits")
        if self.zero & self.one or not (0<=self.zero<=self.mask and 0<=self.one<=self.mask):
            raise ValueError("conflicting or out-of-range masks")

    @property
    def mask(self):
        return (1<<self.width)-1

    def __str__(self):
        return "".join("0" if self.zero >> i & 1 else "1" if self.one >> i & 1 else "?"
                       for i in reversed(range(self.width)))

    def values(self):
        return [x for x in range(self.mask+1) if not x & self.zero and x & self.one == self.one]

    def check(self, b):
        if self.width!=b.width:
            raise ValueError("width mismatch")

    def join(self, b):
        self.check(b)
        return Bits(self.zero & b.zero, self.one & b.one, self.width)

    def meet(self, b):
        self.check(b)
        z, o = self.zero | b.zero, self.one | b.one
        return None if z&o else Bits(z,o,self.width)

    def shl(self, k):
        if type(k) is not int or not 0<=k<self.width:
            raise ValueError("shift outside this model")
        zeros = (self.zero<<k) | ((1<<k)-1)
        return Bits(zeros & self.mask,(self.one<<k) & self.mask,self.width)

    def options(self,i):
        return [0] if self.zero>>i&1 else [1] if self.one>>i&1 else [0,1]


def best(values, width=4):
    mask = (1<<width)-1
    z, o = mask, mask
    for v in values:
        z &= ~(v&mask)
        o &= v
    return None if z&o else Bits(z,o,width)


def add(a,b):
    a.check(b)
    carry = {0}
    z = o = 0
    for i in range(a.width):
        totals = {x+y+c for x,y,c in product(a.options(i), b.options(i), carry)}
        s = {t%2 for t in totals}
        if s=={0}:
            z |= 1<<i
        elif s=={1}:
            o |= 1<<i
        carry = {t//2 for t in totals}
    return Bits(z,o,a.width)


def mul_rules(a,b):
    a.check(b)
    unknown = a.mask ^ ((a.zero|a.one) & (b.zero|b.one))
    fixed = (unknown & -unknown)-1 if unknown else a.mask
    v = a.one*b.one
    low = Bits(~v & fixed, v & fixed, a.width)
    upper = (a.mask^a.zero)*(a.mask^b.zero)
    high = Bits(a.mask & ~((1<<upper.bit_length())-1),0,a.width)
    return low,high,low.meet(high)


def families(width):
    return [Bits(z,o,width) for z,o in product(range(1<<width),repeat=2) if z&o==0]


def study():
    values = {a:a.values() for a in families(4)}
    scores,exact = [0]*4,[0]*4
    stronger = 0
    for a,b in product(values,repeat=2):
        pairs = list(product(values[a],values[b]))
        if add(a,b)!=best(x+y for x,y in pairs):
            raise AssertionError(f"addition is not optimal for {a} + {b}")
        oracle = best(x*y for x,y in pairs)
        results = (*mul_rules(a,b),oracle)
        counts = []
        for i,ans in enumerate(results):
            if ans is None or ans.join(oracle)!=ans:
                raise AssertionError(f"unsound rule {i} for {a} * {b}")
            counts.append(bin(ans.zero | ans.one).count("1"))
            scores[i] += counts[-1]
            exact[i] += ans==oracle
        stronger += counts[2]>max(counts[:2])
    return scores,exact,stronger


if __name__=="__main__":
    for limit in (252,253):
        for model in ("integer","checked","wrap"):
            print(limit, model, *run(limit, model))
    a,b = Bits(8,1),Bits(12,1)
    print("addition",a,b,add(a,b))
    scores,exact,stronger = study()
    print("add matches best on all 6561 pairs")
    for i,key in enumerate(("low","high","meet","best")):
        print(key, "known",scores[i],"exact",exact[i])
    print("strictly better than either",stronger)
    print("independent",best(x*y for x,y in product(range(16),repeat=2)))
    print("square",best(x*x for x in range(16)))
    v = Bits(1,2)
    print("inputs",v,v,"meet",mul_rules(v,v)[2],
          "independent",best(x*y for x,y in product(v.values(),repeat=2)),
          "square",best(x*x for x in v.values()))
