"""Reproduce the chapter 14–17 snapshots and deliberately faulty variants."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

from toycc.transforms import construct
from toycc.interpreter import View
from toycc.transforms.optimizer import Analyses, ORDER, optimize
from toycc.transforms import scalar
from toycc.ir.ssa_ir import Function, SSA, dump, run, verify
from toycc.driver import read_module

ROOT = Path(__file__).resolve().parents[2]


def build(file):
    functions = read_module((ROOT / "programs" / (file + ".toy")).read_text())[1]
    return functions, {name: construct.construct(fn) for name, fn in functions.items()}


def show(x):
    return "?" if x is scalar.PENDING else "*" if x is scalar.MANY else str(x)


def propagation():
    functions, original = build("scalar")
    for name in ("route", "later"):
        print(name)
        trace = []
        scalar.analyze(original[name], functions[name].params, trace)
        for i, (facts, edges) in enumerate(trace):
            print("scan", i + 1, *(k + "=" + show(v) for k, v in sorted(facts.items())))
            print("may", *sorted(p + "->" + q for p, q in edges))
    trace = []
    optimize(functions, original, trace=trace)
    for name in ("route", "share", "siblings", "unused", "exact"):
        print(name, "input")
        last = original[name]
        dump(last)
        for r, step, module in trace:
            if last != module[name]:
                print(name, r, step)
                last = module[name]
                dump(last)


def phi_case(effect, wrong):
    """Change the surviving input after propagation but before editing the CFG."""
    text = (ROOT / "programs" / "scalar.toy").read_text()
    if effect:
        text = text.replace("x = 7", "x = outside(7)")
    fn = read_module(text)[1]["route"]
    ir = construct.construct(fn)
    scalar.constants(ir, fn.params)
    if wrong:
        ir.phis["B3"]["v1.1"]["B2"] = 1
    scalar.prune(ir, fn.params)
    verify(fn, ir)
    return ir, run({"route": ir}, "route")


def phi():
    for effect in (False, True):
        for wrong in (False, True):
            ir, (result, log, path) = phi_case(effect, wrong)
            print("outside(7)" if effect else "7", "wrong" if wrong else "correct",
                  "verified", result, log, "->".join(path))
            print("B3", *ir.graph["B3"])


def memory():
    functions, original = build("memory")
    without, _ = optimize(functions, original, summaries=False)
    after, _ = optimize(functions, original)
    for name in ("pair", "compare", "twice", "mayStop", "readOnly", "clobber", "expanded"):
        print(name, "before")
        dump(original[name])
        if after[name] != without[name]:
            print(name, "opaque")
            dump(without[name])
        print(name, "after")
        dump(after[name])


def cost():
    functions, original = build("motion")
    after, _ = optimize(functions, original, order=("licm",))
    for name in ("report", "risky"):
        print(name, "before")
        dump(original[name])
        print(name, "licm")
        dump(after[name])
    for n in (0, 1, 5):
        for tag, module in (("input", original), ("licm", after)):
            result, log, route = run(module, "report", n, 4, 2)
            code = module["report"].graph
            print(n, tag, result, log, "static", sum(map(len, code.values())),
                  "executed", sum(len(code[b]) for b in route))


def ordering():
    functions, original = build("memory")
    name = "decide"
    for order in (ORDER, ("cse", "forward", "constants", "prune", "dse", "licm", "dce")):
        print(*order)
        trace = []
        _, report = optimize(functions, original, order=order, trace=trace)
        last = original[name]
        dump(last)
        for r, step, module in trace:
            if module[name] != last:
                print(r, step)
                last = module[name]
                dump(last)
        print("whole module", report.rounds, "rounds", "stable", report.converged)


def merge(refresh):
    # Both tails repeat x+1. Sharing the tail is valid, reusing T's u on F is not.
    graph = {"A": [("br", "c", "T", "F")],
             "T": [("add", "u", "x", 1), ("call", "w", "u"), ("jump", "J")],
             "J": [("add", "v", "x", 1), ("ret", "v")],
             "F": [("jump", "X")],
             "X": [("add", "s", "x", 1), ("ret", "s")]}
    fn = Function(graph, {"c": "bool", "x": "i32"}, "i32")
    ir = SSA(deepcopy(graph), {b: {} for b in graph},
             dict(fn.params, u="i32", w="i32", v="i32", s="i32"))
    verify(fn, ir)
    cache = Analyses(ir)
    old = cache.dominance()[1]["J"]
    ir.graph["F"][-1] = ("jump", "J")
    del ir.graph["X"], ir.phis["X"], ir.types["s"]
    verify(fn, ir)
    if refresh:
        cache.invalidate_cfg()
    parent = cache.dominance()[1]
    print("invalidate", refresh, "idom(J)", old, "->", parent["J"])
    scalar.cse(ir, parent)
    dump(ir)
    verify(fn, ir)


def faults():
    try:
        merge(False)
    except ValueError as error:
        print("caught", error)
    else:
        raise AssertionError("stale tree passed verification")
    merge(True)
    functions, original = build("failures")
    optimized, _ = optimize(functions, original)
    for name in functions:
        broken = deepcopy(optimized)
        code = broken[name].graph["A"]
        code[0], code[1] = code[1], code[0]  # deliberately change evaluation order
        verify(functions[name], broken[name])
        for tag, module in (("before", original), ("after", optimized), ("swapped", broken)):
            cells = [9]
            args = (View(cells, 0, 1), 1) if name == "write" else (2**31 - 1,)
            result, log, _ = run(module, name, *args)
            print(name, tag, result, "calls", log, "memory", cells if name == "write" else None)


LESSONS = dict(propagation=propagation, phi=phi, memory=memory, cost=cost, ordering=ordering, faults=faults)


def transcript(lesson):
    buf = StringIO()
    with redirect_stdout(buf):
        LESSONS[lesson]()
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lesson", nargs="?", choices=list(LESSONS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    for which in ([flags.lesson] if flags.lesson else LESSONS):
        path = ROOT / "results" / ("opt-" + which + ".txt")
        text = transcript(which)
        if flags.write:
            path.write_text(text)
        elif flags.check:
            if text != path.read_text():
                raise SystemExit(f"changed: {path}")
            print("OK", path.name)
        else:
            print(text, end="")
