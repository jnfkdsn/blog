"""Regression checks for chapters 18–23. Run this file directly for the full matrix."""
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
import ctypes as ct
import platform
import shutil
import sys
import unittest

from toycc.backend.x86.allocate import POOL, allocate, verify_home
from experiments.backend.cover import cover
from toycc.interpreter import View
from toycc.backend.x86.machine import select, serialize
from toycc import native
from experiments.optimization.opt_demo import build
from tests.test_optimizer import cases, MAX
from toycc.driver import compile_asm
from toycc.backend.x86.x86 import emit, frame_for, listing
from toycc.ir.ssa_ir import run, verify

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "programs" / "backend.toy").read_text()
SUPPORTED = sys.platform == "linux" and platform.machine() == "x86_64" and shutil.which("gcc")


def more():
    for x in (-2**31, -1, 0, 5, MAX-8, MAX-7, MAX-1, MAX):
        yield "backend", "bridge", (x,), None
        yield "backend", "hold", (x,), None
        for y in (1, -1, 7):
            yield "backend", "plus", (x, y), None
            yield "backend", "pressure", (x, y, 3), None
            yield "backend", "plan", (y, x), None
        for flag in (False, True):
            yield "backend", "choose", (flag, x), None
        for index in (-1, 0, 1):
            a = [41]
            yield "backend", "edge", (View(a, 0, 1), index, x), a
    for n in range(10):
        yield "backend", "descend", (n,), None
        yield "backend", "swap", (31, 12, n), None
        yield "backend", "swap", (MAX, -1, n), None
    for x, y, n, idx in product((0, 1), (0, 1), (0, 1, 2), (-1, 0, 1, 2)):
        cells = [10, MAX, -3]
        a, b = View(cells, x, n), View(cells, y, n)
        for name in ("six", "send"):
            yield "backend", name, (a, b, idx, 1), cells
        yield "views", "replace", (a, idx, b), cells
        yield "arguments", "shared", (a,), cells
    for n, dx, length in product(range(9), (-1, 0, 1, 4), (0, 3, 8)):
        cells = list(range(20))
        cells[6] = MAX
        yield "motion", "fill", (View(cells, 4+dx, length), View(cells, 4, 8), n), cells
    for x, y in product((-2**31, -1, 0, 32768, MAX), repeat=2):
        yield "multiply", "multiply", (x, y), None


def matrix():
    groups = defaultdict(list)
    for file, name, args, cells in [*cases(), *more()]:
        groups[file].append((name, args, cells))
    sources = {k: (ROOT / "programs" / (k + ".toy")).read_text() for k in groups if k != "multiply"}
    sources["multiply"] = "fn multiply(x:i32, y:i32)->i32 { return x*y }"
    total = 0
    for method, opt, mode in product(("idf", "sealed"), (False, True), ("stack", "scan", "color")):
        count = 0
        for k, calls in groups.items():
            checked = native.check(sources[k], calls, method=method, opt=opt, mode=mode)
            count += sum(1 for _ in checked)
        print(method, "opt" if opt else "raw", mode, count, flush=True)
        total += count
    print("modules", len(groups), "native comparisons", total)


def layouts():
    f, module = build("backend")
    fn, ir = f["plan"], module["plan"]
    for order in permutations(ir.graph):
        ir.graph = {k: ir.graph[k] for k in order}
        verify(fn, ir)
        machine = select(fn, ir)
        yield fn, module, machine


class Mechanics(unittest.TestCase):
    def test_layout(self):
        for _, module, machine in layouts():
            self.assertEqual(run(module, "plan", 0, 0)[0], True)
            facts, home = allocate(machine)
            self.assertEqual(facts.points[1][0], "A.0.in")
            self.assertEqual(listing("plan", machine, facts, home).splitlines()[1], "A")
            self.assertEqual([b for b, _ in machine.layout()],
                             ["A"] + [k for k in machine.blocks if k != "A"])
            labels = [s for s in emit("plan", machine, home).splitlines() if s.startswith(".L.")]
            self.assertEqual(labels[0], ".L.plan.A:")

    def test_patterns(self):
        a, b, c = (("slot", n) for n in "abc")
        t = ("add", a, ("mul", b, ("lit", 4)))
        self.assertEqual(cover(("sub", t, c))["R"][0], 3)
        self.assertEqual(cover(("sub", c, t))["R"][0], 4)

    def test_all_parallel_sources(self):
        for n in range(1, 6):
            for sources in product(range(n+1), repeat=n):
                values = dict(enumerate(range(n+1)))
                for d, s in serialize(zip(range(n), sources), -1):
                    values[d] = values[s]
                self.assertEqual(tuple(values[i] for i in range(n)), sources)
        for pairs in ([(1, 2), (1, 3)], [(1, -1)]):
            with self.assertRaises(ValueError):
                list(serialize(pairs, -1))

    def test_critical_edge(self):
        functions, ir = build("scalar")
        m = select(functions["route"], ir["route"])
        self.assertEqual(m.blocks["E_B1_B3"], [("parallel", ("v1.1", 1)), ("jump", "B3")])
        self.assertEqual(m.blocks["B1"][-1][-1], "E_B1_B3")
        self.assertEqual(m.blocks["B2"][0], ("parallel", ("v1.1", 7)))

    def test_schedule(self):
        f, s = build("backend")
        original = select(f["plan"], s["plan"], reorder=False).blocks["A"]
        changed = select(f["plan"], s["plan"]).blocks["A"]
        self.assertEqual([x[0] for x in original], ["lt", "add", "lt", "br"])
        self.assertEqual([x[0] for x in changed], ["add", "lt", "lt", "br"])
        f, s = build("failures")
        for name, pair in (("write", ["addr","call"]), ("sum", ["call","add"])):
            self.assertEqual([i[0] for i in select(f[name],s[name]).blocks["A"]][:2], pair)

    def test_illegal_homes(self):
        f, ir = build("backend")
        facts, home = allocate(select(f["bridge"], ir["bridge"]))
        self.assertEqual(facts.across, {"t0.1"})
        self.assertEqual(home["t0.1"], "%rbx")
        with self.assertRaisesRegex(ValueError, "illegal home"):
            verify_home(facts, dict(home, **{"t0.1": "%r10"}), POOL)
        with self.assertRaisesRegex(ValueError, "aliases"):
            verify_home(facts, dict(home, **{"t1.1": "%rbx"}), POOL)

    def test_frame(self):
        f, ir = build("backend")
        for name in f:
            for mode, n in product(("scan", "color", "stack"), range(7)):
                _, home = allocate(select(f[name], ir[name]), mode, n)
                frame = frame_for(home)
                self.assertEqual((8*len(frame.saved) + frame.space) % 16, 0)

    def test_not_in_abi(self):
        with self.assertRaisesRegex(ValueError, "six"):
            compile_asm("fn wide(a:[i32], b:[i32], c:[i32], x:i32)->i32 {return x}")


@unittest.skipUnless(SUPPORTED, "requires GNU/Linux x86-64 and gcc")
class Execution(unittest.TestCase):
    def test_entry_fallthrough(self):
        for fn, module, machine in layouts():
            for mode in ("stack", "scan", "color"):
                _, home = allocate(machine, mode)
                asm = emit("plan", machine, home)
                lib = native.load('.text\n.hidden toy_error\n' + asm +
                                  '\n.section .note.GNU-stack,"",@progbits\n')
                for args, answer in [((0, 0), True), ((7, 0), False),
                                     ((0, -1), False), ((7, MAX), "overflow")]:
                    self.assertEqual(run(module, "plan", *args)[:2], (answer, []))
                    self.assertEqual(native.invoke(lib, fn, "plan", args, None), (answer, [], None))

    def test_ordered_call(self):
        text = SOURCE.replace("quick: bool = x < 7", "quick: bool = outside(3) < 7")
        for reorder in (False, True):
            calls = [("plan", (0, MAX), None), ("plan", (0, 0), None)]
            self.assertEqual(list(native.check(text, calls, reorder=reorder)),
                             [("overflow", [3], None), (True, [3], None)])

    def test_samples(self):
        calls = [(name, args, cells) for k,name,args,cells in more() if k == "backend"]
        for mode, n in [("stack", 0), ("scan", 1), ("scan", 2), ("color", 2), ("scan", 6)]:
            self.assertEqual(len(list(native.check(SOURCE, calls, mode=mode, registers=n,
                                                   opt=n==2, reorder=n!=1))), len(calls))

    def test_preservation(self):
        for mode in ("stack", "scan", "color"):
            lib = native.load(compile_asm(SOURCE, mode=mode, registers=6))
            lib.probe.argtypes = [ct.c_void_p, ct.c_int, ct.c_long]
            for seed, n in product((-37, 1, 2**52), (MAX, 0, 4)):
                lib.reset_host()
                self.assertEqual(lib.probe(lib.toy_fn_hold, n, seed), 1)
                self.assertTrue(lib.aligned())
                self.assertEqual(lib.error_code(), 2 if n == MAX else 0)

    def test_distinct_edge_outcomes(self):
        # Make both paths executable without changing the original course example.
        text = (ROOT / "programs" / "scalar.toy").read_text().replace("fn route()", "fn route(k0:i32)").replace(
            "var k: i32 = 2 + 3", "var k: i32 = k0")
        for mode in ("color", "scan", "stack"):
            out = list(native.check(text, [("route", (x,), None) for x in (4,5)], mode=mode))
            self.assertEqual(out, [(99, [99], None), (8, [], None)])


if __name__ == "__main__":
    matrix()
