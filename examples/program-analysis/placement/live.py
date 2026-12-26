"""One static liveness query and three dynamic paths for each placement."""
from sites import Plan, shapes, trial
from toycc.analysis.dataflow import liveness, definition, uses
import factored
import lazy


def variants():
    g = shapes()["mixed"]
    latest, facts, _ = lazy.solve(g)
    return {
        "original": Plan(set(), set()).prepare(g),
        "earliest": Plan(facts["first"], g.use).prepare(g),
        "latest": latest.prepare(g),
        "ssapre": factored.solve(g)[0].prepare(g),
    }


def at_call(ir):
    """P contains a single call. Compute the intersection at that instruction."""
    _, out, edge = liveness(ir.graph, ir.phis)
    live = out["P"]
    for inst in reversed(ir.graph["P"]):
        before = (live - {definition(inst)}) | uses(inst)
        if inst[0] == "call":
            return out["P"], live & before, edge["LJ", "J"]
        live = before
    raise ValueError("missing call in P")


def compare():
    rows = variants()
    for name, ir in rows.items():
        print(name)
        for b in ("P", "L"):
            for inst in ir.graph[b]:
                print(" ", b, *inst)
        for label, values in zip(("out[P]", "across call", "LJ -> J"), at_call(ir)):
            print(" ", label, *sorted(values))
        for route, c, d in (("L", True, False), ("RJ", False, True), ("K", False, False)):
            args = 8, c, d, 2
            expected, _, path = trial(rows["original"], *args)
            got, n, visited = trial(ir, *args)
            if got != expected or visited != path or route not in visited:
                raise AssertionError((name, route, got, visited))
            print(" ", route, "adds", n, "calls", got[1])


if __name__ == "__main__":
    compare()
