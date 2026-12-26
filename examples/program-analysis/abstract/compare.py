"""Recompute the two textbook comparisons over mathematical integers."""
from math import inf

from domains import (Class, class_join, combine, join, meet, plus, reduced,
                     restrict, times)
from loop import Loop, heads, worklist


def collect(limit, scale):
    """Concrete prefixes of the two deterministic, terminating loops."""
    seen = {p: set() for p in Loop.order}
    i = 0
    while True:
        seen["H"].add(i)
        if i >= limit:
            seen["R"].add(i)
            return seen
        seen["B"].add(i)
        i = scale * i + 4


def path_intervals():
    """One more true edge extends the prefix. Never feed a join back to H."""
    answer = dict.fromkeys(Loop.order)
    h = (0, 0)
    while h is not None:
        b = meet(h, (-inf, 9))
        r = meet(h, (10, inf))
        for p, contribution in zip(Loop.order, (h, b, r)):
            answer[p] = join(answer[p], contribution)
        h = plus(b, (4, 4))
    return answer


def layers():
    concrete = collect(10, 1)
    cover = {p: (min(s), max(s)) for p, s in concrete.items()}
    loop = Loop()
    least = worklist(loop).values
    upper = {"H": heads(delay=0)[-1]}
    for p in ("B", "R"):
        upper[p] = loop.rhs(p, upper)
    # Check the original equations, without a widening in the right-hand side.
    for p in loop.order:
        assert join(loop.rhs(p, upper), upper[p]) == upper[p]
    return {"C": concrete, "alpha(C)": cover, "MOP": path_intervals(),
            "MFP": least, "U": upper}


def affine_interval(b):
    return plus(times((2, 2), b), (4, 4))


def affine_class(b):
    return None if b is None else b.affine(2, 4)


class DoubleLoop(Loop):
    """Same dependency graph. Test i < 7, then assign i = 2*i + 4."""

    def __init__(self, domain):
        self.domain = domain

    def rhs(self, p, x):
        b = x["B"]
        if p == "H":
            if self.domain == "interval":
                return join((0, 0), affine_interval(b))
            if self.domain == "congruence":
                return class_join(Class(0, 0), affine_class(b))
            if self.domain == "product":
                back = None if b is None else reduced(affine_interval(b[0]),
                                                       affine_class(b[1]))
                return combine(reduced((0, 0), Class(0, 0)), back)
            raise ValueError(self.domain)
        guard = (-inf, 6) if p == "B" else (7, inf)
        h = x["H"]
        if self.domain == "interval":
            return meet(h, guard)
        if self.domain == "congruence":
            # Each one-sided guard leaves a whole infinite tail for m > 0.
            if h is None or h.m > 0:
                return h
            return h if guard[0] <= h.r <= guard[1] else None
        return restrict(h, guard)


def products():
    runs = {k: worklist(DoubleLoop(k)).values
            for k in ("interval", "congruence", "product")}
    # These pairs are computed only for display, after both independent runs.
    runs["after"] = {p: reduced(runs["interval"][p], runs["congruence"][p])
                     for p in Loop.order}
    return runs


def members(pair):
    """Display small finite results. The solver does not enumerate the domain."""
    if pair is None:
        return []
    (lo, hi), cls = pair
    return [i for i in range(lo, hi+1) if cls.has(i)]


def interval_text(bounds):
    lo, hi = bounds
    return f"[{lo},{hi}]"


def set_text(values):
    return "{" + ",".join(map(str, sorted(values))) + "}"


def show(name, results, display):
    print(name.ljust(11), "  ".join(p+"="+display(results[p]) for p in Loop.order))


if __name__ == "__main__":
    print("i < 10, i + 4")
    for name, row in layers().items():
        show(name, row, set_text if name == "C" else interval_text)
    print("\ni < 7, 2*i + 4")
    show("C", collect(7, 2), set_text)
    runs = products()
    show("interval", runs["interval"], interval_text)
    show("congruence", runs["congruence"], str)
    for name in ("after", "product"):
        show(name, runs[name], lambda pair: set_text(members(pair)))
