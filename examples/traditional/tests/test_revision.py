"""Regression checks for the optimization lessons. Standard library and Python 3.9+."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from math import ceil
import subprocess
import sys
import unittest

from toycc.transforms import construct
from experiments.optimization import distance
from toycc import interpreter
from toycc.transforms import memory_opt
from experiments.optimization.opt_demo import ROOT, phi_case
from experiments.optimization import reduce_bug as bug
from toycc.transforms import scalar
from toycc.transforms import sealed
from experiments.optimization.tile_reuse import simulate
from experiments.optimization import try_pass


class Reduction(unittest.TestCase):
    def test_first_divergence(self):
        for make in (construct.construct, sealed.construct):
            steps = bug.replay(bug.SOURCE, broken=True, make=make)
            k = bug.first_change(steps)
            self.assertEqual(steps[k][:2], (2, "dse"))
            self.assertEqual(steps[k-1][3], ("bounds", [5], [1]))
            self.assertEqual(steps[k][3], ("bounds", [5], [9]))
            self.assertIs(memory_opt.total, scalar.total)

    def test_statement_minimal(self):
        log = []
        text = bug.reduce(bug.SOURCE, log)
        self.assertNotIn("size", text)
        self.assertEqual(log[0][1], "invalid")
        self.assertEqual(bug.classify(text), "reproduced")
        for stmt, shorter in bug.candidates(text):
            self.assertNotEqual(bug.classify(shorter), "reproduced", stmt)

    def test_before_and_after_repair(self):
        reduced = bug.reduce(bug.SOURCE, [])
        for make, text, i in product((construct.construct, sealed.construct),
                                     (bug.SOURCE, reduced), (0, 1)):
            with self.subTest(make=make.__module__, text=text, i=i):
                bad = bug.replay(text, broken=True, index=i, make=make)
                good = bug.replay(text, broken=False, index=i, make=make)
                self.assertIsNone(bug.first_change(good))
                calls = ([5] if i else [5, 2]) if text == bug.SOURCE else []
                self.assertEqual(good[-1][3], ("bounds", calls, [1]) if i else (0, calls, [2]))
                self.assertEqual(bad[-1][3], ("bounds", calls, [9]) if i else (0, calls, [2]))
                self.assertEqual(bug.first_change(bad) is None, i == 0)

    def test_transcript(self):
        buf = StringIO()
        with redirect_stdout(buf):
            bug.demo()
        self.assertEqual(buf.getvalue(), (ROOT/"results/opt-reduce.txt").read_text())


class Examples(unittest.TestCase):
    def test_propagation_can_hide_bad_phi(self):
        for wrong in (False, True):
            self.assertEqual(phi_case(False, wrong)[1][:2], (8, []))
        self.assertEqual(phi_case(True, False)[1][:2], (8, [7]))
        self.assertEqual(phi_case(True, True)[1][:2], (99, [7, 99]))

    def test_group_distance(self):
        for n, d, w in product(range(17), range(-10, 11), (1, 2, 4, 8)):
            expected, actual = distance.compare(n, d, w)
            self.assertEqual(expected != actual, n >= w and 0 < d < w, (n, d, w))

    def test_tiles(self):
        for bm, bn, bk, spill in product((1, 2, 5, 8), (1, 3, 4, 7, 9), (1, 2, 3, 6),
                                        (True, False)):
            output, moves, peak = simulate(bm, bn, bk, spill=spill)
            self.assertEqual(output, {(i, j): sum((i+t+1)*(2*t+j+1) for t in range(3))
                                      for i in range(5) for j in range(7)})
            self.assertEqual(moves["read A"], 15*ceil(7/bn))
            self.assertEqual(moves["read B"], 21*ceil(5/bm))
            extra = 35*(ceil(3/bk)-1) if spill else 0
            self.assertEqual(moves["read C"], extra)
            self.assertEqual(moves["write C"], 35+extra)
            self.assertEqual(moves["MAC"], 105)
            m, n, k = min(5, bm), min(7, bn), min(3, bk)
            self.assertEqual(peak, m*n + (m+n)*k)

    def test_logs(self):
        for script, out in (("distance", "distance"), ("tile_reuse", "tiles")):
            log = subprocess.check_output([sys.executable, "-m", "experiments.optimization." + script], text=True)
            self.assertEqual(log, (ROOT / f"results/opt-{out}.txt").read_text())


class Practice(unittest.TestCase):
    def test_noop_and_observable_error(self):
        text = (ROOT / "programs" / "failures.toy").read_text()
        cells = [9]
        cases = [((interpreter.View(cells, 0, 1), i), cells) for i in (0, 1)]

        def swap(fn, ir):
            code = ir.graph["A"]
            code[0], code[1] = code[1], code[0]

        for optimized in (True, False):
            self.assertEqual(try_pass.check(text, "write", cases, try_pass.candidate,
                                            optimized=optimized), {"idf": False, "sealed": False})
            with self.assertRaisesRegex(AssertionError, "candidate"):
                try_pass.check(text, "write", cases, swap, optimized=optimized)
        self.assertEqual(cells, [9])

    def test_empty_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            try_pass.check(bug.SOURCE, "stamp", [], try_pass.candidate)
