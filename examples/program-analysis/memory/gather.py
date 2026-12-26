"""Guard two specific toycc SSA transformations. These are not general passes."""
from collections import Counter
from copy import deepcopy
from itertools import product
import sys

from bridge import HERE, View, read_module, build_ssa, verify, run, optimize, dump
from regions import Span, disjoint

old_path = sys.path.copy()
sys.path.insert(0, str(HERE.parent / "placement"))
from hoist import rotated, move
from support import execute
sys.path[:] = old_path

MODES = ("separate", "partial", "same", "empty")


def views(mode, value):
    cells = [value, 8, 9]
    start, size = {"separate": (2, 1), "partial": (1, 1),
                   "same": (0, 1), "empty": (0, 0)}[mode]
    return View(cells, 0, 2), View(cells, start, size)


def apart(idx, dst, whole=False):
    if not idx.length or not dst.length:
        return False  # conservative, preserve the original failure path
    def span(v):
        return Span("i" if v.cells is idx.cells else "d",
                    4*v.start, 4*v.length if whole else 4)
    return disjoint((span(idx),), (span(dst),))


def versions():
    _, functions = read_module((HERE/"gather.toy").read_text())
    original = build_ssa(functions)
    for name in original:
        verify(functions[name], original[name])
    reuse = deepcopy(original)
    g = reuse["gather"]
    # Pin the known callee and both index reads. No imported effect assumptions.
    if (reuse["put"].graph != {"A": [("addr", "t0.1", "v0", 0),
                                     ("store", "t0.1", "v1"), ("ret", 0)]}
            or g.graph["A"][:3] != [("addr", "t0.1", "v1", 0),
                                    ("load", "t1.1", "t0.1"), ("set", "v4.1", "t1.1")]
            or g.graph["B3"][:3] != [("invoke", "t4.1", "put", "v2", "v3"),
                                     ("addr", "t5.1", "v1", 0), ("load", "t6.1", "t5.1")]
            or sum(i[0] in ("store", "invoke") for block in g.graph.values()
                   for i in block) != 1):
        raise ValueError("unexpected teaching example")
    g.graph["B3"][2] = ("set", "t6.1", "v4.1")  # retain both addr checks
    verify(functions["gather"], g)
    return original, reuse, optimize(functions, original)[0]


def observe(pair, policy, mode, old, new):
    data = [10, 20, 30]
    idx, dst = views(mode, old)
    selected = {"original": 0, "blind": 1, "optimizer": 2,
                "whole": int(apart(idx, dst, True)), "guarded": int(apart(idx, dst))}
    module = pair[selected[policy]]
    status, events, _ = run(module, "gather", View(data, 0, 3), idx, dst, new)
    return status, events, idx.cells, data


def loop_versions():
    fn, source = rotated(True)
    base, pre, _ = move(fn, source, "B")
    fast = deepcopy(base)
    if (fast.graph[pre][0] != ("addr", "p.1", "v1", 0)
            or fast.graph["B"][:4] != [("load", "x.1", "p.1"), ("call", "y.1", "x.1"),
                                        ("addr", "q.1", "v2", 0), ("store", "q.1", "i.1")]):
        raise ValueError("unexpected loop")
    fast.graph[pre].insert(-1, fast.graph["B"].pop(0))
    verify(fn, fast)
    return source, base, fast


def loop(triple, policy, n, mode):
    a, b = views(mode, 7)
    selected = {"source": 0, "base": 1, "blind": 2, "guarded": 1 + int(apart(a, b))}
    result, counts, _ = execute(triple[selected[policy]], n, a, b)
    return result, counts["load"]


def check():
    pair = versions()
    errors = Counter()
    for mode, old, new in product(MODES, range(-1, 4), range(-1, 4)):
        args = mode, old, new
        before = observe(pair, "original", *args)
        for policy in ["optimizer", "whole", "guarded"]:
            assert before == observe(pair, policy, *args)
        blind = observe(pair, "blind", *args)
        assert before[1:] == blind[1:]
        assert (before != blind) == (mode == "same" and 0 <= old < 3 and old != new)
        if before != blind:
            errors["missed bounds" if before[0] == "bounds" else "wrong row"] += 1
    return dict(errors)


if __name__ == "__main__":
    pair = versions()
    print("guarded branch only")
    dump(pair[1]["gather"])
    for mode in MODES:
        a, b = views(mode, 0)
        print(mode, "whole", apart(a, b, True), "slots", apart(a, b))
        for n in [1, 3]:
            print("  0 ->", n, "original/blind/guarded",
                  *(observe(pair, p, mode, 0, n)[0] for p in ("original", "blind", "guarded")))
    print("100 cases, mismatches for blind reuse:", check())
    triple = loop_versions()
    for mode in MODES:
        for p in ["base", "guarded", "blind"]:
            print("loop", mode, p, loop(triple, p, 3, mode))
