"""Recreate one lesson at a time. No writes by default. Python 3.9+."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

from toycc.transforms import construct
from toycc.analysis import dataflow
from toycc.interpreter import View
from toycc.transforms import sealed
from toycc.ir.ssa_ir import Function, SSA, dump, run, verify
from toycc.driver import read_module

ROOT = Path(__file__).resolve().parents[2]


def source(name, *, use_y=False):
    text = (ROOT / "programs" / (name + ".toy")).read_text()
    if use_y:
        text = text.replace("return x\n", "return x + y\n")
    return read_module(text)[1][name]


def fmt(xs):
    return "{" + ", ".join(sorted(xs)) + "}"


def i_sites(ds):
    return fmt(f"{b}:{i}" for v, b, i in ds if v == "v4")


def flow():
    fn = source("mark")
    for kind, params in [(dataflow.reaching, (fn.params,)), (dataflow.liveness, ()),
                         (dataflow.available, ())]:
        results = []
        for reverse in (False, True):
            trace = []
            results.append(kind(fn.graph, *params, reverse=reverse, trace=trace))
            print(kind.__name__, "reverse" if reverse else "forward", len(trace), "visits")
            for b, old, new, queue in trace:
                show = i_sites if kind is dataflow.reaching else fmt
                if kind is dataflow.available:
                    show = lambda ds: fmt(" ".join(map(str, d)) for d in ds)
                print(" ", b, show(old), "->", show(new), "queue", *queue)
        assert results[0] == results[1]
    rd_in, rd_out = dataflow.reaching(fn.graph, fn.params)
    live_in, live_out, _ = dataflow.liveness(fn.graph)
    print("block RD-in(i) RD-out(i) LIVE-in LIVE-out")
    for b in fn.graph:
        print(b, i_sites(rd_in[b]), i_sites(rd_out[b]), fmt(live_in[b]), fmt(live_out[b]))
    for x, n in [(2, 0), (2, 1), (0, 1), (2, 2)]:
        cells = [x, 99]
        result, events, path = run({"mark": construct.construct(fn)}, "mark",
                                   View(cells, 0, 1), View(cells, 1, 1), n)
        print(x, n, "->".join(path), "ret", result, "calls", events, "memory", cells)


def dominators():
    for name in ("mark", "carry"):
        graph = source(name).graph
        dom, parent, df = dataflow.dominance(graph)
        print(name, "block Dom parent DF")
        for b in graph:
            print(b, fmt(dom[b]), parent[b], fmt(df[b]))


def construction():
    for use_y in (False, True):
        fn = source("carry", use_y=use_y)
        print("return x + y" if use_y else "return x")
        for prune in (False, True):
            plan = construct.place(fn.graph, fn.params, prune=prune)
            print("prune", prune, "for x, y, i only")
            for b, vs in plan.items():
                if selected := vs & {"v2", "v3", "v4"}:
                    print(" ", b, fmt(selected))
    fn = source("carry")
    trace = []
    ir = construct.construct(fn, trace)
    for event in trace:
        print(*event)
    dump(ir)
    for arg in ("v2.4", "t0.1", "v2.3", "v2.1"):
        candidate = deepcopy(ir)
        candidate.phis["B6"]["v2.2"]["B5"] = arg
        try:
            verify(fn, candidate)
        except ValueError as e:
            print(arg, "rejected:", e)
        else:
            output = run({"carry": candidate}, "carry", View([3, -1], 0, 2), 2)
            print(arg, "passes:", *output)


def swap():
    graph = {
        "A": [("jump", "H")],
        "H": [("lt", "more", "i", "n"), ("br", "more", "T", "X")],
        "T": [("add", "next", "i", 1), ("jump", "H")],
        "X": [("mul", "t", "x", 10), ("add", "r", "t", "y"), ("ret", "r")],
    }
    fn = Function(graph, dict.fromkeys(["v0", "v1", "n"], "i32"), "i32")
    phis = {b: {} for b in graph}
    phis["H"] = {"x": {"A": "v0", "T": "y"}, "y": {"A": "v1", "T": "x"},
                 "i": {"A": 0, "T": "next"}}
    types = dict.fromkeys("v0 v1 n x y i next t r".split(), "i32")
    ir = SSA(graph, phis, dict(types, more="bool"))
    verify(fn, ir)
    return ir


def edge_live():
    from toycc.ir import paths
    ir = construct.construct(source("mark"))
    dump(ir)
    inside, out, edges = dataflow.liveness(ir.graph, ir.phis)
    for b in ir.graph:
        print(b, "in", fmt(inside[b]), "out", fmt(out[b]))
    for (p, b), vs in edges.items():
        print(p, "->", b, fmt(vs))
    ir = swap()
    dump(ir)
    for n in range(3):
        print("swap", n, paths.run(ir.graph, phis=ir.phis, v0=2, v1=5, n=n)[0])
    for where in ("AJ", "A", "J"):
        before = {"AJ": (2, 5), "AK": (2, 5), "BJ": (7, 8)}
        print("copy at", where, [a if where in edge else b for edge, (a, b) in before.items()])


def demand():
    trace = []
    ir = sealed.construct(source("carry"), trace=trace)
    for event in trace:
        print(*event)
    dump(ir)


DEMOS = {"flow": flow, "dominators": dominators, "construction": construction,
         "edge-live": edge_live, "sealed": demand}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", choices=DEMOS, nargs="?")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, demo in DEMOS.items():
        if args.demo and args.demo != name:
            continue
        if not args.check:
            demo()
            continue
        output = StringIO()
        with redirect_stdout(output):
            demo()
        if output.getvalue() != (ROOT / "results" / (name + ".txt")).read_text():
            raise SystemExit("different output: " + name)
        print(name, "ok")
