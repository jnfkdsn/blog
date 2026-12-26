"""Run from examples/program-analysis/memory. See README.md for expected results."""
from itertools import combinations
from sys import argv
from collections import Counter

from cells import SAMPLES, collect, concrete, tiny
from inclusion import solve, scan
from unify import Classes
from heap import Heap, reachable, snapshots
from regions import Span, alternatives, classify, modref
from versions import Op, Flow, store, read, X, Y, diamond, repeat, overwrite


def fmt(d):
    return " ".join(f"{k}={sorted(d[k])}" for k in sorted(d) if d[k])


def pointers():
    for name, code in SAMPLES.items():
        tr, log = [], []
        sets, costs = solve(code, trace=tr)
        cl = Classes(code, trace=log)
        print(name)
        if name not in ("empty", "pending"):
            print("  observed", fmt(collect(code)[0]))
        print("  inclusion", fmt(sets), dict(costs))
        print("  classes", fmt(cl.expand()), dict(cl.solve_cost))
        if name == "late":
            print(*tr, sep="\n")
            print("  no replay", fmt(solve(code, replay=False)[0]))
        if name in ("pending", "empty"):
            print(" ", str(log), "woken", cl.solve_cost["wake"])
            print("  eager", fmt(Classes(code, eager=True).expand()))
        if name == "cycle":
            print("  collapsed", dict(solve(code, collapse=True)[1]))
        if name == "fork":
            for points in (sets, cl.expand()):
                print("  *p vs *q", classify(*(alternatives(points[v], [0], 4)
                                                for v in ("p", "q"))))


def reordered():
    """Reverse constraint input, never the concrete execution order."""
    changed = normal = hits = 0
    for code in tiny():
        first = Classes(code).expand()
        second = Classes(reversed(code)).expand()
        lower = solve(code)[0]
        assert all(lower[x] <= second[x] for x in lower)
        if first != second:
            changed += 1
            normal += sum(1 for _ in concrete(code)) == len(code)
        for x, y in combinations("pqab", 2):
            hits += bool(second.get(x, set()) & second.get(y, set()))
    return dict(hits=hits, changed=changed, completed_among_changed=normal)


def census():
    total = Counter()
    for code in tiny():
        seen, actual = collect(code)
        ref, _ = scan(code)
        sets, _ = solve(code)
        cl = Classes(code)
        expanded = cl.expand()
        assert ref == sets == solve(code, collapse=True)[0]
        assert all(seen[x] <= sets[x] <= expanded[x] for x in sets)
        total["programs"] += 1
        for pair in combinations(("p", "q", "a", "b"), 2):
            a, b = pair
            inc = bool(sets.get(a, set()) & sets.get(b, set()))
            uni = a in sets and b in sets and cl.aliases(a, b)
            assert (tuple(sorted(pair)) in actual) <= inc <= uni
            total["queries"] += 1
            total["observed"] += tuple(sorted(pair)) in actual
            total["inclusion"] += inc
            total["classes"] += uni
    return dict(total)


def heaps():
    for recent in [False, True]:
        h = snapshots(recent)
        print("recent", recent, fmt(h.env), fmt(h.fields))
        print("*q", sorted(h.get("q")), "*p", sorted(h.get("p")))
    h = Heap(True)
    h.allocate("inner", "T")
    h.allocate("box", "S")
    h.put("box", h.env["inner"])
    for root in ["inner", "box"]:
        print("publish", root, "reachable", sorted(reachable(h.fields, h.env[root])))


def from_targets(code):
    """Read a after a conditional *q = 9. a and b have 4-byte scalar payloads.
    The prefix computes pointers only. Analyze sets, execute on the actual target.
    """
    code = tuple(code)
    env = {}
    steps = 0
    for steps, env in enumerate(concrete(code), 1):
        if env.get("a") is not None or env.get("b") is not None:
            raise ValueError("a and b are reserved for scalar payloads")
    if steps != len(code) or env.get("q") not in {"a", "b"}:
        raise ValueError("need a completed pointer prefix with q pointing to a or b")
    actual = diamond(store(Span(env["q"], 0, 4), 9))
    sets, _ = solve(code)
    plans = {}
    for name, rows in (("sets", sets), ("classes", Classes(code).expand())):
        choices = alternatives(rows["q"], [0], 4)
        g = diamond(Op("store", (), choices, 9))
        blockers = g.clobbers("J", (X,))
        value = g.forward("J")
        results = []
        for path in ([0], [1]):
            original = actual.execute(path)
            change = {} if value is None else {"J": value}
            assert original == actual.execute(path, replace=change)
            results.append(original[1][0][1])
        plans[name] = sorted(rows["q"]), sorted(blockers), value, results
    return plans


def memory():
    prefix = SAMPLES["fork"]
    for name, code in (("one source", prefix[:-1]), ("fork", prefix)):
        for method, plan in from_targets(code).items():
            print(name, method, "q/defs/replacement/readings", *plan)
    for name, op in [("separate", store(Y, 9)), ("same", store(X, 9)),
                     ("partial", store(Span("a", 2, 4), 9)),
                     ("readonly", Op("call", None, ())), ("writeonly", Op("call", (), None)),
                     ("unknown", Op("call", None, None))]:
        print(name, modref(op.reads, op.writes, (X,)))
        for g, b in [(diamond(op), "J"), (repeat(op), "B")]:
            trace = []
            ans = g.clobbers(b, (X,), trace)
            print(" ", b, g.phi, trace, sorted(ans), "forward", g.forward(b))
    for upper, fail in [(True, False), (False, False), (True, True)]:
        g = overwrite(upper, fail)
        print("write upper", upper, "fail", fail, "observer", g.observer("A"))
        for choice in [0, 1]:
            a, b = (g.execute([choice], skip=s) for s in (None, "A"))
            print(" ", choice, a[0], "same", a == b)


if __name__ == "__main__":
    actions = {"pointers": pointers, "heaps": heaps, "memory": memory,
               "census": lambda: print(census()), "reordered": lambda: print(reordered())}
    if len(argv) != 2 or argv[1] not in actions:
        raise SystemExit("choose " + " | ".join(actions))
    actions[argv[1]]()
