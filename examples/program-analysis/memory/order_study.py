"""Order study for cells.py. Keep the concrete program fixed throughout.

closure() computes the unconditional specification from scratch. It does not
use Classes, select a representative node, or consult the inclusion solution.
"""
from itertools import permutations
from random import Random
from cells import concrete, names, tiny
from inclusion import scan
from unify import Classes


def closure(code):
    code = tuple(code)
    edges = [(("L", x), ("T", x)) for x in names(code)]
    colors = {node: node for pair in edges for node in pair}

    def combine(a, b):
        old, new = colors[a], colors[b]
        if old == new:
            return False
        for node in colors:
            if colors[node] == old:
                colors[node] = new
        return True

    for op, x, y in code:
        if op in ("&", "new"):
            combine(("T", x), ("L", y))
        elif op == "=":
            combine(("T", x), ("T", y))
        elif op == "read":
            edges.append((("T", y), ("T", x)))
        else:
            edges.append((("T", x), ("T", y)))

    # Examine all pairs again after a change. This simple reference favors
    # independence from the efficient implementation over running time.
    while True:
        changed = False
        for a, b in edges:
            for c, d in edges:
                if colors[a] == colors[c]:
                    changed |= combine(b, d)
        if not changed:
            return partition(colors)


def partition(colors):
    blocks = {}
    for node, color in colors.items():
        blocks.setdefault(color, set()).add(node)
    return frozenset(frozenset(block) for block in blocks.values())


def observed(graph):
    # Classes.make allocates T_x immediately before L_x. Read the original
    # ids, including empty target classes, not just the rows in expand().
    ids = {}
    for x, loc in graph.objects.items():
        if graph.label[loc-1] != "T(" + x + ")":
            raise ValueError("check node allocation in Classes")
        ids["L", x] = graph.find(loc)
        ids["T", x] = graph.find(loc-1)
    return partition(ids)


def supplied(code):
    """Sufficient static condition. Check existence, never dereference all paths."""
    code = tuple(code)
    rows, _ = scan(code)
    for op, _, y in code:
        if op in ("=", "write") and not rows[y]:
            return False
        if op == "read" and not any(rows[o] for o in rows[y]):
            return False
    return True


def check(code, orders):
    reference = closure(code)
    count = 0
    for order in orders:
        g = Classes(order)
        if observed(g) != reference or g.counts["pending"] != g.counts["wake"]:
            raise AssertionError((code, order, reference, observed(g), g.counts))
        count += 1
    return count


def completed(code):
    return sum(1 for _ in concrete(code)) == len(code)


def longer(rng, length=16):
    """Generate a straight-line program, accepting only successful next steps."""
    slots = list("pqrabc")
    code = []
    for _ in range(length):
        while True:
            op = rng.choice(("&", "new", "=", "read", "write"))
            statement = op, rng.choice(slots), rng.choice(("@S", "@T") if op == "new" else slots)
            if completed(code + [statement]):
                code.append(statement)
                break
    return code


if __name__ == "__main__":
    programs = good = extra = normal_runs = extra_runs = 0
    for code in tiny():
        programs += 1
        if completed(code):
            if not supplied(code):
                raise AssertionError(code)
            good += 1
            normal_runs += check(code, permutations(code))
        elif supplied(code):
            extra += 1
            extra_runs += check(code, permutations(code))
    print("short programs", programs)
    print("completed", good, "orders", normal_runs)
    print("stopped but supplied", extra, "orders", extra_runs)

    rng = Random(2306)
    runs = 0
    for _ in range(500):
        code = longer(rng)
        if not supplied(code):
            raise AssertionError(code)
        runs += check(code, (rng.sample(code, len(code)) for _ in range(12)))
    print("long programs 500 length 16 seed 2306 orders", runs)
    print("all partitions match the unconditional closure; no pending requests remain")
