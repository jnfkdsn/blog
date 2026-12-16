"""Differential execution and deliberate faults. Run with python3 -m unittest test_ssa."""
from copy import deepcopy
from itertools import product
import subprocess
import sys
import unittest
from toycc.transforms import construct
from toycc.analysis import dataflow
from toycc.interpreter import View
from toycc.ir import paths
from toycc.transforms import sealed
from experiments.ssa.ssa_demo import ROOT, source, swap
from toycc.driver import read_module
from toycc.ir.ssa_ir import run, verify
from toycc.frontend import tree


class Execution(unittest.TestCase):
    def compare(self, text, name, inputs):
        bodies, module = read_module(text)
        graphs = {k: f.graph for k, f in module.items()}
        variants = [
            {k: make(f) for k, f in module.items()} for make in
            (construct.construct, sealed.construct,
             lambda f: sealed.construct(f, reversed(dataflow.cfg(f.graph)[0])))]
        for args in inputs:
            with self.subTest(name=name, args=args):
                # Copy the entire tuple at once. Views may share one allocation.
                original = deepcopy(args)
                result, calls = tree.run(bodies[name], *original, functions=bodies)
                plain = deepcopy(args)
                actual, events, route = paths.run(graphs[name], functions=graphs, **{
                    f"v{i}": x for i, x in enumerate(plain)})
                self.assertEqual((type(result), result, calls, original),
                                 (type(actual), actual, events, plain))
                for ssa in variants:
                    copy = deepcopy(args)
                    new, log, blocks = run(ssa, name, *copy)
                    self.assertEqual((type(result), result, calls, original, route),
                                     (type(new), new, log, copy, blocks))

    def test_mark(self):
        def inputs():
            for x, n, region in product((-2**31, -1, 0, 1, 2, 2**31-1), (-1, 0, 1, 2, 4),
                                        ((0, 1), (1, 1), (1, 0))):
                cells = [x, 99]
                yield View(cells, 0, 1), View(cells, *region), n
        self.compare((ROOT / "programs" / "mark.toy").read_text(), "mark", inputs())

    def test_carry_and_live_y(self):
        def inputs():
            for xs in product((-1, 0, 3, 2**31-1), repeat=3):
                for n in range(5):
                    yield View(list(xs), 0, 3), n
        text = (ROOT / "programs" / "carry.toy").read_text()
        for program in (text, text.replace("return x", "return x + y")):
            self.compare(program, "carry", inputs())

    def test_calls_and_early_exits(self):
        for file, name, args in [
            ("calls", "pick", [(True,), (False,)]),
            ("loops", "scan", product([True, False], range(-1, 8))),
            ("parity", "score", [(i,) for i in range(9)]),
            ("branches", "choose", product([False, True], [0, 8, 2**31-1])),
            ("arguments", "shared", [(View([5], 0, 1),)]),
            ("views", "guarded", product([View([], 0, 0), View([2], 0, 1)], [True, False])),
        ]:
            self.compare((ROOT / "programs" / (file + ".toy")).read_text(), name, args)

    def test_nested_with_overwrite_pending(self):
        self.compare("""fn nested(n: i32, x: i32) -> i32 {
            var i: i32 = 0
            while i < n {
                var j: i32 = 0
                while j < i {
                    j = j + 1
                    if j > 3 { break }
                    if j < 2 { continue }
                    x = x + outside(j)
                    if x > 15 { return x }
                }
                i = i + 1
            }
            return x
        }""", "nested", product(range(9), [-1, 5, 10, 2**31-1]))

    def test_swap(self):
        ir = swap()
        self.assertEqual([paths.run(ir.graph, phis=ir.phis, n=n, v0=2, v1=5)[0]
                          for n in range(3)], [25, 52, 25])


class CommandLine(unittest.TestCase):
    def check_cli(self, *args, expected_status=0):
        cmd = [sys.executable, "-B", "-m", "toycc", "--emit", "ssa", "programs/" + args[0], *args[1:]]
        job = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=10)
        self.assertEqual(job.returncode, expected_status, job.stderr)
        return job.stdout

    def test_argument_views(self):
        for b, expected in [("0:1", "0 calls [1] memory [1, 99]"),
                            ("1:1", "1 calls [1] memory [0, 1]"),
                            ("1:0", "bounds calls [] memory [0, 99]")]:
            out = self.check_cli("mark.toy", "--memory", "0,99", "--run", "0:1", b, "1")
            self.assertEqual(out.count(expected), 3)
            self.assertEqual(out.count("path A->B1->B2->B4"), 2)

    def test_method_and_entry(self):
        out = self.check_cli("carry.toy", "--method", "idf")
        self.assertIn("carry idf", out)
        self.assertNotIn("sealed", out)
        self.assertEqual(out.count(" = phi "), 3)
        self.check_cli("parity.toy", "--run", "3", expected_status=2)
        out = self.check_cli("parity.toy", "--entry", "score", "--run", "3")
        self.assertEqual(out.count("-3 calls [3, 2, 1, 0]"), 3)


class Construction(unittest.TestCase):
    def setUp(self):
        self.fn = source("carry")
        self.ir = construct.construct(self.fn)

    def test_candidates(self):
        for use_y in (False, True):
            fn = source("carry", use_y=use_y)
            for prune in (False, True):
                plan = construct.place(fn.graph, fn.params, prune=prune)
                actual = {(b, v) for b, vs in plan.items() for v in vs if v in ("v2", "v3", "v4")}
                expected = {("B1", "v2"), ("B1", "v4"), ("B6", "v2")}
                if not prune or use_y:
                    expected.update([("B1", "v3"), ("B6", "v3")])
                self.assertEqual(actual, expected)
                if prune:
                    self.assertEqual(sum(map(len, plan.values())), len(expected))

    def test_edges_and_types(self):
        for arg, error in [("v2.4", "unavailable"), ("t0.1", "type mismatch"),
                           ("missing", "undefined"), (True, "type mismatch")]:
            self.ir.phis["B6"]["v2.2"]["B5"] = arg
            with self.assertRaisesRegex(ValueError, error):
                verify(self.fn, self.ir)
        del self.ir.phis["B6"]["v2.2"]["B5"]
        with self.assertRaisesRegex(ValueError, "incoming"):
            verify(self.fn, self.ir)

    def test_duplicate(self):
        self.ir.graph["A"].insert(0, ("set", "v2.1", 0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify(self.fn, self.ir)

    def test_order(self):
        code = self.ir.graph["B6"]
        code[0], code[1] = code[1], code[0]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            verify(self.fn, self.ir)

    def test_wrong_but_well_formed(self):
        args = View([3, -1], 0, 2), 2
        expected = run({"carry": self.ir}, "carry", *args)
        self.ir.phis["B6"]["v2.2"]["B5"] = "v2.3"
        verify(self.fn, self.ir)
        wrong = run({"carry": self.ir}, "carry", *args)
        self.assertEqual((expected[0], wrong[0]), (13, 10))
        self.assertEqual(expected[1:], wrong[1:])

    def test_seal_protocol(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            sealed.construct(self.fn, ["A"])
        reader = sealed.Reader(self.fn, self.fn.graph, None)
        reader.seal("B1")
        with self.assertRaisesRegex(ValueError, "new predecessor"):
            reader.fill("A", self.fn.graph["A"], ["B1"])

    def test_all_checked_programs(self):
        for file in sorted((ROOT / "programs").glob("*.toy")):
            if file.stem in ("type-error", "errors"):
                continue
            for fn in read_module(file.read_text())[1].values():
                for make in (construct.construct, sealed.construct):
                    verify(fn, make(fn))
