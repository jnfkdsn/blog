"""A closed, typed fragment: function values, copies, and unary calls.

All variables, including formals and result slots, have unique global names.
Keep a row per function, not per invocation. No globals or external pointers.
"""
from collections import defaultdict

# keep(f) = f. The two integer kernels next and twice return integers and
# do not receive function pointers, so only keep has pointer flow.
FORMAL = {"keep": "keep.f", "next": None, "twice": None}
BASE = (("address", "factory", "keep"), ("address", "hot", "next"),
        ("copy", "keep.ret", "keep.f"), ("call", "A", "factory", "hot", "op"),
        ("call", "B", "op", None, None))
EXTRA = (("address", "cold", "twice"), ("call", "C", "factory", "cold", "other"))


def discover(code):
    program = tuple(code)
    points, edges, waves = defaultdict(set), set(), []
    while True:
        added, links = set(), set()
        for op, *args in program:
            if op == "address":
                dest, f = args
                added.add((dest, f))
            elif op == "copy":
                dest, src = args
                added.update((dest, g) for g in points[src])
            elif op == "call":
                site, target, arg, dst = args
                for f in points[target]:
                    links.add((site, f))
                    slot = FORMAL[f]
                    if slot is not None:
                        added.update((slot, g) for g in points[arg])
                        added.update((dst, g) for g in points[f+".ret"])
            else:
                raise ValueError(op)
        delta = {(x, f) for x, f in added if f not in points[x]}
        fresh = links - edges
        if not (delta or fresh):
            return edges, {x: v for x, v in points.items() if v}, waves
        waves.append((sorted(delta), sorted(fresh)))
        for x, f in delta:
            points[x].add(f)
        edges |= fresh


def returns(base=True):
    """Each round admits one more activation on a finite returning path."""
    identity = {(x, x) for x in range(8)} if base else set()
    pairs, sizes = set(), []
    while True:
        new = identity | {(x, (y+2) % 8) for x, y in pairs}
        if new == pairs:
            return pairs, sizes
        sizes.append(len(new))
        pairs = new


if __name__ == "__main__":
    for code in (BASE, BASE+EXTRA):
        graph, _, waves = discover(code)
        for i, (facts, links) in enumerate(waves, 1):
            print(i, "values", facts, "calls", links)
        print("edges", sorted(graph))
    for flag in (True, False):
        result, counts = returns(flag)
        print("base", flag, "sizes", counts, "R(1)", sorted(y for x, y in result if x == 1))
