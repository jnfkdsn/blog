"""Independent behavior checks for every optimization boundary, including failure effects."""
from copy import deepcopy
from itertools import product
import subprocess
import sys
import unittest

from toycc.transforms import construct
from toycc import interpreter
from toycc.interpreter import View
from experiments.optimization.groups import grouped, MAX
from toycc.transforms.memory_opt import writers
from experiments.optimization.opt_demo import ROOT, build, transcript, LESSONS
from toycc.transforms.optimizer import optimize
from toycc.transforms import scalar
from toycc.transforms import sealed
from toycc.driver import read_module
from toycc.ir.ssa_ir import run


def cases():
    scalars = (-2**31, -1, 0, 1, 4, MAX-1, MAX)
    yield "scalar", "route", (), None
    yield "scalar", "later", (), None
    yield "scalar", "exact", (), None
    for x in scalars:
        yield "failures", "sum", (x,), None
        for c in (False, True):
            for name in ("share", "siblings"):
                yield "scalar", name, (c, x), None
        for size in (0, 1, 2):
            m = [x, 99]
            a = View(m, 0, size)
            yield "scalar", "unused", (a, x), m
            yield "failures", "write", (a, x), m
            for name in ("pair", "twice", "readOnly", "decide", "expanded"):
                yield "memory", name, (a,), m
            yield "memory", "mayStop", (a, x), m
            for start, length in ((0, 1), (1, 1), (1, 0)):
                b = View(m, start, length)
                for name in ("compare", "clobber"):
                    yield "memory", name, (a, b), m
                for n in (0, 1, 3):
                    yield "mark", "mark", (a, b, n), m
        for n in (-1, 0, 1, 5):
            yield "motion", "report", (n, x, 2), None
            yield "motion", "risky", (n, x), None
    for xs, n in product(product((-1, 0, 2, MAX), repeat=3), range(5)):
        m = list(xs)
        yield "carry", "carry", (View(m, 0, 3), n), m
    for n in range(7):
        yield "parity", "score", (n,), None
        yield "loops", "scan", (True, n), None
    for c in (True, False):
        yield "calls", "pick", (c,), None


def differential():
    cache = {}
    inputs = runs = 0
    for file, name, args, cells in cases():
        if file not in cache:
            bodies, functions = read_module((ROOT / "programs" / (file + ".toy")).read_text())
            versions = []
            for make in (construct.construct, sealed.construct):
                original = {k: make(fn) for k, fn in functions.items()}
                saved = deepcopy(original)
                trace = []
                _, report = optimize(functions, original, trace=trace)
                if original != saved or not report.converged:
                    raise AssertionError(file)
                versions.extend((make.__module__, r, s, m) for r, s, m in
                                [(0, "initial", original)] + trace)
            cache[file] = bodies, {k: f.graph for k, f in functions.items()}, versions
        bodies, graphs, versions = cache[file]
        expected = interpreter.compare(bodies, graphs, name, args, cells)
        inputs += 1
        for method, r, step, module in versions:
            inputs_copy, mem = deepcopy((args, cells))
            v, log, _ = run(module, name, *inputs_copy)
            runs += 1
            if type(v) is not type(expected[0]) or (v, log, mem) != expected:
                raise AssertionError((file, name, args, method, r, step, expected, v, log, mem))
    return inputs, runs


def lanes():
    bodies, functions = read_module((ROOT / "programs" / "motion.toy").read_text())
    graphs = {k: f.graph for k, f in functions.items()}
    original = {k: construct.construct(f) for k, f in functions.items()}
    after, _ = optimize(functions, original)
    count = 0
    for n, off, length, peak in product(range(10), (-8, -1, 0, 1, 8), (0, 3, 8),
                                         (-1, 0, 2, 3, 5, 7)):
        m = list(range(24))
        if peak >= 0:
            m[8 + peak] = MAX
        args = (View(m, 8 + off, length), View(m, 8, 8), n)
        result, log, expected = interpreter.compare(bodies, graphs, "fill", args, m)
        copy, cells = deepcopy((args, m))
        actual, calls, _ = run(after, "fill", *copy)
        v, steps = grouped(*args)
        if ((actual, calls, cells) != (result, log, expected)
                or (v, [], m) != (result, log, expected)):
            raise AssertionError((n, off, length, peak, result, actual, v, steps, expected, m))
        count += 1
    return count


def count(ir, op):
    return sum(i[0] == op for code in ir.graph.values() for i in code)


class Optimization(unittest.TestCase):
    def test_cli_at_each_boundary(self):
        log = subprocess.check_output([
            sys.executable, "-m", "toycc", "--emit", "ssa", str(ROOT / "programs" / "memory.toy"),
            "--entry", "decide", "--opt", "--trace", "--memory", "9", "--run", "0:1"
        ], text=True)
        for method in ("idf", "sealed"):
            self.assertIn(method + ".2.prune 8 calls [] memory [7]", log)

    def test_all_boundaries(self):
        self.assertGreater(differential()[0], 0)

    def test_groups(self):
        self.assertGreater(lanes(), 0)

    def test_late_edge(self):
        functions, module = build("scalar")
        ir, history = module["later"], []
        facts, edges = scalar.analyze(ir, {}, history)
        self.assertEqual(history[0][0]["v0.1"], 0)
        self.assertIs(facts["v0.1"], scalar.MANY)
        self.assertIn(("B1", "B3"), edges - history[0][1])
        ir.graph = dict(reversed(ir.graph.items()))
        self.assertEqual(scalar.analyze(ir, {}), (facts, edges))
        self.assertIs(scalar.join(True, 1), scalar.MANY)

    def test_live_join(self):
        fn, before = build("scalar")
        out, _ = optimize(fn, before, order=("constants", "prune"))
        route = out["route"]
        self.assertIn("B3", route.graph)
        self.assertNotIn("B4", route.graph)
        self.assertFalse(route.phis["B3"])
        self.assertEqual(route.graph["B5"][-1], ("ret", 8))
        self.assertEqual(count(out["exact"], "add"), 1)

    def test_phi_input_tracks_edge_when_not_constant(self):
        text = (ROOT / "programs" / "scalar.toy").read_text().replace("x = 7", "x = outside(7)")
        _, f = read_module(text)
        ir, _ = optimize(f, {k: construct.construct(fn) for k, fn in f.items()})
        self.assertFalse(ir["route"].phis["B3"])
        self.assertEqual(run(ir, "route")[:2], (8, [7]))

    def test_only_remaining_input_is_a_call_result(self):
        _, f = read_module("fn f(x: i32) -> i32 { if true { x = outside(x) } return x }")
        out, _ = optimize(f, {"f": construct.construct(f["f"])})
        self.assertEqual(run(out, "f", 6)[:2], (6, [6]))
        self.assertFalse(any(out["f"].phis.values()))

    def test_removal(self):
        fn, before = build("scalar")
        after, _ = optimize(fn, before)
        self.assertEqual([count(after[n], "add") for n in ("share", "siblings")], [1, 3])
        self.assertEqual([i[0] for i in after["unused"].graph["A"]],
                         ["call", "add", "addr", "ret"])

    def test_store_observers(self):
        fn, before = build("memory")
        after, _ = optimize(fn, before)
        self.assertEqual([count(after[n], "store") for n in ("twice", "mayStop")], [1, 2])
        self.assertEqual([count(after[n], "load") for n in
                          ("pair", "compare", "readOnly", "clobber")], [0, 2, 0, 1])
        opaque, _ = optimize(fn, before, summaries=False)
        self.assertEqual(count(opaque["readOnly"], "load"), 1)
        self.assertIn("visit", writers({k: v for k, v in before.items() if k != "peek"}))

    def test_overwrite_does_not_cross_read(self):
        _, fn = read_module("""fn f(a: [i32], b: [i32]) -> i32 {
            a[0] = 3
            var x: i32 = b[0]
            a[0] = 5
            return x
        }""")
        ir, _ = optimize(fn, {"f": construct.construct(fn["f"])})
        a = View([0], 0, 1)
        self.assertEqual(run(ir, "f", a, a)[0], 3)
        self.assertEqual(a.cells, [5])

    def test_early_exit_and_visible_effect(self):
        _, fn = read_module("""fn f(a: [i32], c: bool) -> i32 {
            a[0] = outside(1)
            if c { return 0 }
            a[0] = 2
            return 0
        }""")
        out, _ = optimize(fn, {"f": construct.construct(fn["f"])})
        for c in (False, True):
            a = View([9], 0, 1)
            self.assertEqual(run(out, "f", a, c)[:2], (0, [1]))
            self.assertEqual(a.cells, [1 if c else 2])

    def test_convergence_and_budget(self):
        fn, before = build("memory")
        once, report = optimize(fn, before, budget=1)
        self.assertFalse(report.converged)
        self.assertEqual(count(once["decide"], "br"), 1)
        after, report = optimize(fn, before)
        self.assertTrue(report.converged)
        self.assertEqual(count(after["decide"], "br"), 0)
        self.assertEqual(optimize(fn, after)[0], after)
        with self.assertRaises(ValueError):
            optimize(fn, before, order=("typo",))

    def test_loop_motion(self):
        fn, before = build("motion")
        after, _ = optimize(fn, before, order=("licm",))
        self.assertEqual(after["risky"], before["risky"])
        self.assertEqual(after["report"].graph["A"][-2][0], "lt")

    def test_faults_and_transcripts(self):
        for which in LESSONS:
            self.assertEqual(transcript(which), (ROOT / "results" / f"opt-{which}.txt").read_text())
        self.assertIn("caught u unavailable", transcript("faults"))
        self.assertIn("swapped bounds calls [7]", transcript("faults"))
        self.assertIn("swapped overflow calls []", transcript("faults"))


if __name__ == "__main__":
    print("inputs, SSA runs", differential())
    print("grouped cases", lanes())
