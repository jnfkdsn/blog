"""Run the worked experiments from this directory. No pass edits the input module."""
import argparse
from itertools import product

from common import (HI, LO, View, compare, deepcopy, definition, dump, module,
                    observe, verify)
from toycc.ir.ssa_ir import Function, SSA
import propagation as cp
import predicates
import control
import numbering


def delayed():
    graph = {"A": [("br", "v0", "L", "R")],
             "L": [("jump", "J")], "R": [("jump", "K")],
             "K": [("jump", "J")], "J": [("ret", "v")]}
    phis = {b: {} for b in graph}
    phis["J"] = {"v": {"L": 0, "K": 1}}
    fn = Function(graph, {"v0": "bool"}, "i32")
    ir = SSA(graph, phis, {"v0": "bool", "v": "i32"})
    verify(fn, ir)
    return fn, ir


def propagation(fns, ssas):
    for name in ("route", "later", "share", "siblings", "unused", "exact"):
        fn, ir = fns[name], ssas[name]
        env = cp.environments(ir, fn.params)
        plain = cp.solve(ir, fn.params, conditional=False)
        for b, code in ir.graph.items():
            names = list(ir.phis[b]) + [definition(i) for i in code if definition(i)]
            for v in names:
                if env[b][v] != plain.values[v]:
                    raise AssertionError((name, b, v))
        values, edges, count, sweeps = cp.reference(ir, fn.params)
        runs = [cp.solve(ir, fn.params, stack=t) for t in (False, True)]
        for run in runs:
            if run.edges != edges or run.values != values:
                raise AssertionError(name)
        print(name, "sweeps", sweeps, "edges", len(edges),
              "definitions sweep/FIFO/LIFO", count, runs[0].visits, runs[1].visits)
        if name == "route":
            print("  v1.1 all edges / conditional", cp.fmt(plain.values["v1.1"]),
                  cp.fmt(values["v1.1"]))
            print("  v0.1 at exits", {b: cp.fmt(env[b]["v0.1"]) for b in env})
    for n in ("same", "differ", "route", "later"):
        fn, ir = fns[n], ssas[n]
        print(n, "before")
        dump(ir)
        run = cp.solve(ir, fn.params)
        if n == "later":
            for stack in (False, True):
                print("LIFO" if stack else "FIFO")
                print(*cp.solve(ir, fn.params, stack=stack).log, sep="\n")
        print("edges", sorted(run.edges))
        print("after")
        edited = cp.simplify(fn, ir)
        dump(edited)
        inputs = [(False,), (True,)] if fn.params else [()]
        compare(n, fn, ir, edited, inputs)
        print("returns", [observe(n, edited, args)[0][0] for args in inputs])


def faults(fns, ssas):
    fn, ir = delayed()
    dump(ir)
    for omit in (None, "edge"):
        a = cp.solve(ir, fn.params, omit=omit)
        print("delayed FIFO omit", omit, "phi", cp.fmt(a.values["v"]))
        print(*a.log, sep="\n")
    print("delayed runs", [observe("d", ir, (b,))[0][0] for b in (True, False)])
    for stack in (False, True):
        for omit in (None, "edge", "value"):
            a = cp.solve(ssas["later"], {}, stack=stack, omit=omit)
            print("later", "LIFO" if stack else "FIFO", "omit", omit,
                  "phi", cp.fmt(a.values["v0.1"]), "exit", ("B1", "B3") in a.edges)
            if stack and omit == "value":
                print(*a.log, sep="\n")


def pair(shared):
    a = View([42], 0, 1)
    return a, a if shared else View([42], 0, 1)


def stale(fn, ir):
    """Negative control only. Pretend the second load returns the first value."""
    edited = deepcopy(ir)
    b = ir.graph["A"][-1][2]
    edited.graph[b][-1] = ("jump", ir.graph[b][-1][2])
    from common import prune
    prune(edited, fn.params)
    verify(fn, edited)
    return edited


def guards(fns, ssas):
    for n in ("gate", "corner", "again"):
        fn, ir = fns[n], ssas[n]
        at, edges = predicates.infer(fn, ir, "v0")
        dump(ir)
        print(n, at, edges)
        edited = predicates.simplify(fn, ir, "v0")
        dump(edited)
        for i in (-1, 0, 99, 100, 127, 128):
            print(i, observe(n, edited, (i,))[0])
    good = ssas["changed"]
    bad = stale(fns["changed"], good)
    dump(good)
    reused = predicates.reuse_places(fns["changed"], good)
    print("after reusing the checked place")
    dump(reused)
    for shared in (False, True):
        print("shared", shared, "original / checked place / stale",
              *(observe("changed", code, pair(shared))[0] for code in (good, reused, bad)))


def deletion(fns, ssas):
    for n in ("two", "quiet", "sound", "risk", "choose", "unused", "wait", "useless"):
        fn, ir = fns[n], ssas[n]
        print(n)
        dump(ir)
        pd, parent, deps = control.postdom(ir.graph)
        for b in ir.graph:
            print(b, "post", sorted(x or "Exit" for x in pd[b]),
                  "parent", parent[b] or "Exit", "controlled by", sorted(deps[b]))
        print("marked", sorted(control.mark(ir)[0], key=str))
        edited, redirects = control.simplify(fn, ir)
        print("redirect", redirects)
        dump(edited)
    for n in ("same", "differ"):
        fn, orig = fns[n], ssas[n]
        for title, start in (("ADCE", orig), ("SCCP then ADCE", cp.simplify(fn, orig))):
            result, redirects = control.simplify(fn, start)
            compare(n, fn, orig, result, [(False,), (True,)])
            print(n, title, "redirect", redirects)
            dump(result)
    for n in ("quiet", "sound", "risk"):
        for c in (False, True):
            print(n, c, HI, observe(n, ssas[n], (c, HI))[0])


def gvn(fns, ssas):
    for n in ("share", "siblings", "partial", "changed"):
        fn, ir = fns[n], ssas[n]
        print(n)
        dump(ir)
        for mode in ("local", "dom", "join"):
            edited, log = numbering.dag(fn, ir, local=mode == "local", merge=mode == "join")
            print(mode, log)
        dump(edited)
        if n != "changed":
            inputs = list(product((False, True), (LO, -1, 0, 8, HI-1, HI)))
            print("original vs join", compare(n, fn, ir, edited, inputs))
            for args in ((False, 8), (True, HI)):
                print(args, observe(n, edited, args)[0])
    bad = deepcopy(ssas["siblings"])
    bad.graph["B3"][-1] = ("ret", "t0.1")
    try:
        verify(fns["siblings"], bad)
    except ValueError as err:
        print("wrong representative:", err)
    else:
        raise AssertionError("non-dominating use")
    for n in ("unchanged", "reread"):
        fn, ir = fns[n], ssas[n]
        checked = predicates.reuse_places(fn, ir)
        edited, log = numbering.reads(fn, checked)
        print(n, "before load numbering")
        dump(checked)
        for b, v, key, old in log:
            print(b, v, key, "reuse", old)
        dump(edited)
        for c in (False, True):
            args = (View([42], 0, 1), c) if n == "unchanged" else (*pair(True), c)
            compare(n, fn, ir, edited, [args])
            print("c", c, observe(n, edited, args)[0])
    fn, ir = fns["caller"], ssas["caller"]
    checked = predicates.reuse_places(fn, ir)
    edited, log = numbering.reads(fn, checked)
    print("caller", log)
    dump(edited)
    for x, shared in ((42, True), (42, False), (LO, True)):
        a = View([x], 0, 1)
        args = (a, a if shared else View([x], 0, 1))
        compare("caller", fn, ir, edited, [args], program=ssas)
        print("shared", shared, x, observe("caller", edited, args, program=ssas)[0])
    for n in ("twins", "apart"):
        edited, steps, replacements = numbering.refine(fns[n], ssas[n])
        print(n)
        dump(ssas[n])
        for i, colors in enumerate(steps):
            print(i, "same add/copy/phi",
                  *(colors[x] == colors[y] for x, y in
                    [("t1.1", "t2.1"), ("v1.3", "v2.3"), ("v1.1", "v2.1")]))
        print("reuse", replacements)
        dump(edited)
        print("n=3", observe(n, edited, (3,))[0])


if __name__ == "__main__":
    tasks = {"propagate": propagation, "faults": faults, "guards": guards,
             "delete": deletion, "gvn": gvn}
    parser = argparse.ArgumentParser()
    parser.add_argument("example", choices=tasks)
    tasks[parser.parse_args().example](*module())
