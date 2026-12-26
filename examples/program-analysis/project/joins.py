"""u8 modular arithmetic. Either branch can supply a start, any finite trip count."""
from collections import deque
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Mask:
    zeros: int
    ones: int

    def __str__(self):
        return "".join("1" if self.ones>>i&1 else "0" if self.zeros>>i&1 else "?"
                       for i in reversed(range(8)))


def number(x):
    return Mask(255 ^ x, x)


def merge(a,b):
    if a is None or b is None:
        return b if a is None else a
    return Mask(a.zeros & b.zeros, a.ones & b.ones)


def plus(x,d):
    """Independent known bits for x, constant d. Drop final carry."""
    if x is None:
        return None
    z = o = 0
    carry = {0}
    for i in range(8):
        digit = [1] if (x.ones>>i)&1 else [0] if (x.zeros>>i)&1 else [0,1]
        totals = {c+u+((d>>i)&1) for c,u in product(carry,digit)}
        bits = {n%2 for n in totals}
        if bits == {0}:
            z |= 1<<i
        if bits == {1}:
            o |= 1<<i
        carry = {n//2 for n in totals}
    return Mask(z,o)


def low(x):
    return None if x is None else Mask(x.zeros | 254, x.ones & 1)


def sparse(starts,d=None):
    """Revisit only users. x joins the live inputs and optional back edge."""
    seed = None
    for n in starts:
        seed = merge(seed,number(n))
    deps = {"x":("next",) if d is not None else (), "bit":("x",)}
    if d is not None:
        deps["next"] = ("x",)
    values = dict.fromkeys(deps)
    queue, trace = deque(["x"]), []
    while queue:
        dst = queue.popleft()
        if dst == "x":
            out = merge(seed,values.get("next"))
        elif dst == "bit":
            out = low(values["x"])
        else:
            out = plus(values["x"],d)
        if out != values[dst]:
            assert merge(values[dst],out)==out
            values[dst] = out
            trace.append((dst,str(out)))
            for user,inputs in deps.items():
                if dst in inputs and user not in queue:
                    queue.append(user)
    return values, trace


def concrete(starts,d=None):
    seen = set(starts)
    todo = list(seen)
    while d is not None and todo:
        x = (todo.pop()+d)%256
        if x not in seen:
            seen.add(x)
            todo.append(x)
    return seen


def flat(xs):
    return next(iter(xs)) if len(xs)==1 else "unknown"


def report():
    for a,d in [((7,7),None), ((7,9),None), ((7,8),None), ((7,),None),
                ((7,9),2), ((7,9),1)]:
        reachable = concrete(a,d)
        ans, trace = sparse(a,d)
        expected = flat({x&1 for x in reachable})
        const = flat(reachable)
        print(a,"step",d,"reachable",len(reachable),"path bit",expected,
              "flat then and",const&1 if type(const) is int else "unknown",
              "x",ans["x"],"bit",ans["bit"])
        if d is not None:
            print(" ",*trace)


if __name__=="__main__":
    report()
