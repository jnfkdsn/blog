"""Solve the worked example over mathematical integers. No machine wrap."""
import sys
from math import inf
from pathlib import Path
from domains import (Class, reduced, combine, restrict, increment,
                     meet, join, plus, widen, narrow)
from checker import check
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataflow"))
from equations import Run, worklist


class Loop:
    order = ["H", "B", "R"]
    users = {"H": ["B", "R"], "B": ["H"], "R": []}

    def __init__(self, product=False):
        self.product = product

    def start(self):
        return Run(dict.fromkeys(self.order))

    def rhs(self, p, x):
        if p == "H":
            if self.product:
                return combine(reduced((0, 0), Class(0, 0)), increment(x["B"], 4))
            return join((0, 0), plus(x["B"], (4, 4)))
        guard = (-inf, 9) if p == "B" else (10, inf)
        return (restrict if self.product else meet)(x["H"], guard)


def next_head(head, limit):
    guard = (-inf, limit-1) if limit is not None else (-inf, inf)
    return join((0, 0), plus(meet(head, guard), (4, 4)))


def heads(limit=10, delay=None, thresholds=(), budget=40):
    """At most budget header updates. Refuse to call an unfinished prefix a solution."""
    x = (0, 0)
    thresholds = tuple(thresholds)
    history = [x]
    for k in range(budget):
        raw = next_head(x, limit)
        if join(x, raw) == x:
            return history
        merged = join(x, raw)
        x = merged if delay is None or k < delay else widen(x, merged, thresholds)
        history.append(x)
    raise RuntimeError("iteration budget exceeded")


def certificate(values, product=False):
    def encode(v):
        if v is None:
            return []
        bounds, cls = v if product else (v, None)
        pair = [n if n not in (-inf, inf) else None for n in bounds]
        # A singleton needs no separate congruence.
        if cls is not None and cls.m > 1:
            return pair+[cls.r, cls.m]
        return pair
    return {p: encode(v) for p, v in values.items()}


if __name__ == "__main__":
    for name, delay, thresholds in [
        ("plain", None, ()), ("widen", 0, ()), ("delay 2", 2, ()),
        ("threshold 12", 0, (12,)), ("threshold 16", 0, (16,)),
        ("threshold 12,13", 0, (12, 13))]:
        path = heads(delay=delay, thresholds=thresholds)
        h = path[-1]
        n = narrow(h, next_head(h, 10))
        print(name, "upper", [b for _, b in path], "narrow", n, "exit", meet(n, (10, inf)))
    print("unguarded widen", heads(limit=None, delay=0))
    for product in [False, True]:
        loop = Loop(product)
        r = worklist(loop)
        cert = certificate(r.values, product)
        print("reduced" if product else "interval", cert, check(cert) or "proved")
        for p, changed, v, q in r.trace:
            if p == "H" and changed:
                print(" H", v)
    print("guard 0..9 with step 4", reduced((0, 9), Class(0, 4)))
    print("addresses", Class(0, 4).affine(4, 4096+8))
