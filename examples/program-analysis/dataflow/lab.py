"""Run from this directory with Python 3.9+."""
import argparse
from itertools import permutations
from cfg import LIMIT, collect, load
from equations import Constants, Live, Reaching, System, path_outputs, rounds, worklist


def display(value):
    if isinstance(value, tuple):
        return "@".join(value)
    return str(value)


def facts(items):
    return "{" + ", ".join(sorted(map(display, items))) + "}"


def trace(n):
    g = load("count")
    s = g.initial([n])
    for k in range(80):
        p, i, vals, _ = s
        print(k, f"{p}.{i}" if p is not None else i, dict(vals))
        if p is None:
            return
        s = g.step(s)
    print("trace stopped after 80 states; execution may continue")


def query(reached, point, name):
    states = [(dict(e), dict(t)) for p, i, e, t in reached if (p, i) == point]
    return (facts({e[name] for e, _ in states}),
            facts({t[name] for _, t in states}))


def observations():
    g = load("origin")
    for choices in [[True], [False], [True, False]]:
        states = collect(g, [[v] for v in choices])
        print("origin", choices, "J.1 x, writes:", *query(states, ("J", 1), "x"))
    g = load("count")
    for inputs in [[0], [0, 2], [-1, 0, 2]]:
        states = collect(g, [[n] for n in inputs])
        print("count", inputs, len(states), "tagged states")
        for p in ["H", "B", "R"]:
            print(p+".0 n, writes:", *query(states, (p, 0), "n"))
    print("CFG only: H -> B -> H -> ... (no exit required by edges)")


def checked():
    g = load("checked")
    states = collect(g, [[True], [False]])
    for i in [0, 1]:
        print(f"checked J.{i} y, writes:", *query(states, ("J", i), "y"))
    origins = worklist(System(g, Reaching(g))).values["J"]
    print(" normal CFG writes", facts({loc for v, loc in origins if v == "y"}))
    print(" terminal outcomes", sorted(i for p, i, _, _ in states if p is None))


def zero():
    g = load("zero")
    inputs = [-LIMIT, -1, 0, 1, LIMIT-1]
    seen = collect(g, [[x] for x in inputs])
    a = Constants(g)
    per = a.join(v for _, v in path_outputs(g, a, "E"))
    result = worklist(System(g, a)).values["E"]
    print("zero x samples", inputs)
    print(" sampled z", query(seen, ("E", 1), "z")[0],
          "MOP", per["z"], "MFP", result["z"])


def fmt(order):
    return " ".join(order) or "-"


def schedules():
    """Keep the CFG and FIFO policy fixed, permute only the initial queue."""
    g = load("count")
    s = System(g, Reaching(g))
    reference = rounds(s).values
    correct, failed = 0, []
    for order in permutations(s.order):
        run = worklist(s, order=order, omit=("B", "H"))
        bad = s.audit(run.values)
        same = run.values == reference
        print("".join(order), "pops", "".join(step[0] for step in run.trace),
              "audit", fmt(bad), "matches" if same else "differs")
        if same:
            correct += 1
        else:
            failed.append("".join(order))
    print("matches", correct, "differs", len(failed), *failed)


def queue():
    g = load("count")
    s = System(g, Reaching(g))
    for title, r in [("synchronous", rounds(s)), ("queue", worklist(s)),
                     ("B before H", worklist(s, order=["E", "B", "H", "R"])),
                     ("omit B->H", worklist(s, omit=("B", "H")))]:
        print(title, "evaluations", r.evaluations, "changes", r.changes,
              "enqueued", r.enqueued)
        for p, changed, val, waiting in r.trace:
            print(" ", p, "+" if changed else "=", facts(val), "|", fmt(waiting))
        bad = s.audit(r.values)
        print(" audit:", fmt(bad))
        for p, (old, required) in bad.items():
            print(" ", p, facts(old), "requires", facts(required))
    for name in ["count", "spin"]:
        g = load(name)
        s = System(g, Live())
        print(name, "excluded", facts(g.dead), "live IN")
        for p, val in sorted(worklist(s).values.items()):
            print(" ", p, facts(val))


def paths():
    for case, targets, var in [("sum", ["J"], "z"), ("repeat", ["T", "F"], "x")]:
        g = load(case)
        states = collect(g, [[True], [False]])
        a = Constants(g)
        solution = worklist(System(g, a)).values
        rd = Reaching(g)
        for p in targets:
            index = len(g.blocks[p])-1
            exact, writes = query(states, (p, index), var)
            print(case, f"{p}.{index}", var, "concrete", exact, "from", writes)
            contributions = list(path_outputs(g, a, p))
            for route, value in contributions:
                print(" ", " -> ".join(route), var, "=", value[var])
            print(" MOP", a.join(v for _, v in contributions)[var],
                  "MFP", solution[p][var])
            origins = rd.join(v for _, v in path_outputs(g, rd, p))
            print(" CFG writes", facts({loc for v, loc in origins if v == var}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", nargs="?", default="all",
                        choices=["trace", "collect", "checked", "queue", "schedules", "paths", "zero", "all"])
    parser.add_argument("n", nargs="?", type=int, default=1)
    opt = parser.parse_args()
    for cmd, action in [("trace", lambda: trace(opt.n)), ("collect", observations),
                        ("checked", checked), ("queue", queue), ("schedules", schedules),
                        ("paths", paths), ("zero", zero)]:
        if opt.experiment in (cmd, "all"):
            action()
