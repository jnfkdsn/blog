"""Witness interference at a read or write point, including dead destinations."""
from itertools import combinations

from checker.ir import writes
from checker.graph import fields, require


POOL = ("%r10", "%rbx", "%r12", "%r13", "%r14", "%r15")


def live_points(m):
    # For each virtual name find a path to a use, stopping at its next write.
    nodes = {(b, i): row for b, code in m.blocks.items() for i, row in enumerate(code)}
    succ = {(b, i): [(b, i+1)] if i+1 < len(m.blocks[b]) else [(s, 0) for s in m.succ[b]]
            for b, i in nodes}
    prev = {n: set() for n in nodes}
    for n, targets in succ.items():
        for t in targets:
            prev[t].add(n)
    live = {n: m.operands(row) for n, row in nodes.items()}
    for n in nodes:
        for v in list(live[n]):
            todo = [n]
            while todo:
                for pred in prev[todo.pop()]:
                    if v not in live[pred] and v not in writes(nodes[pred]):
                        live[pred].add(v)
                        todo.append(pred)
    points = [("entry", set(m.args))]
    across = set()
    for (b, i), row in nodes.items():
        out = set().union(*(live[n] for n in succ[b, i]))
        dst = set(writes(row))
        if row[0] == "call":
            across.update(out - dst)
        points.append((f"{b}:{i+1} read", live[b, i]))
        points.append((f"{b}:{i+1} write", out | dst))
    return points, across


def verify(m, home, registers):
    points, across = live_points(m)
    fields(home, set().union(*(g for _, g in points)), "location table")
    for v, h in home.items():
        require((type(h) is int and 0 <= h < 4096) or h in registers, f"{v}: illegal location {h}")
        require(h != "%r10" or v not in across, f"{v}: %r10 is clobbered across call")
    for where, group in points:
        seen = {}
        for v in sorted(group):
            h = home[v]
            require(h not in seen, f"{where}: {seen.get(h)} and {v} both in {h}")
            seen[h] = v


def describe(m):
    points, across = live_points(m)
    occupied = {}
    for i, (_, group) in enumerate(points):
        for x in group:
            occupied.setdefault(x, set()).add(i)
    real, holes = [], []
    for x, y in combinations(sorted(occupied), 2):
        a, b = occupied[x], occupied[y]
        if a & b:
            real.append((x, y))
        elif max(min(a), min(b)) <= min(max(a), max(b)):
            holes.append((x, y))
    print(f"  {len(real)} conflicts, {len(holes)} added by whole intervals: {holes[:8]}")
    print(f"  across call: {sorted(across)}")
    for label, names in points:
        print(f"  {label:20} {' '.join(sorted(names))}")
