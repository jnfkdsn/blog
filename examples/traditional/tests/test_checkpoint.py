"""Check the worked example with independent expectations. No learner extension."""
from itertools import product
from pathlib import Path
import unittest

from experiments.checkpoint import build, execute, variant, wrong_binding
from toycc.interpreter import View, compare
from toycc.frontend.source import compile_text
from toycc.ir import lower


class Checkpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, cls.graph = build()

    def test_recorded_source_location(self):
        source = (Path(__file__).resolve().parents[1] / "programs/mark.toy").read_bytes().decode("utf-8")
        left, right = self.body[-1].args[0].args
        self.assertEqual((left.op, left.args, left.ty), ("read", (4,), "i32"))
        self.assertEqual(source[slice(*left.span)], "i")
        self.assertEqual((right.op, right.ty, right.args[0].ty), ("load", "i32", "place(i32)"))
        self.assertEqual(source[slice(*right.span)], "a[0]")

    def test_small_inputs(self):
        # The first possible break is the first positive integer greater than old.
        for old, n, b in product((-2, 0, 1, 3, 2**31-1), (-1, 0, 1, 2, 3, 4),
                                 ((0, 1), (1, 1), (1, 0))):
            memory = [old, 99]
            event = max(1, old + 1)
            if n < event:
                expected = max(0, n) - old, [], memory
            elif b[1] == 0:
                expected = "bounds", [], memory
            else:
                memory[b[0]] = event
                expected = event - memory[0], [event], memory
            original, graph, _ = execute(self.body, self.graph, [old, 99], (0, 1), b, n)
            self.assertEqual(original, expected, (old, n, b))
            self.assertEqual(graph, expected, (old, n, b))

    def test_errors_before_and_after_the_loop(self):
        for a, b, n, expected in [
                ((0, 0), (1, 1), 0, ("bounds", [], [-2**31, 99])),
                ((0, 1), (1, 1), 0, ("overflow", [], [-2**31, 99])),
                ((0, 1), (1, 1), 1, ("overflow", [1], [-2**31, 1]))]:
            original, graph, _ = execute(self.body, self.graph, [-2**31, 99], a, b, n)
            self.assertEqual(original, expected)
            self.assertEqual(graph, expected)

    def test_each_fault_and_their_combination(self):
        for bad_i, bad_a, same, apart in [(False, False, 0, 1), (True, False, -1, 0),
                                         (False, True, 1, 1), (True, True, 0, 0)]:
            graph = variant(self.graph, header=bad_i, saved=bad_a)
            for b, expected in [((0, 1), (same, [2], [2, 99])), ((1, 1), (apart, [2], [1, 2])),
                                ((1, 0), ("bounds", [], [1, 99]))]:
                _, got, path = execute(self.body, graph, [1, 99], (0, 1), b, 3)
                self.assertEqual(got, expected)
                self.assertEqual(path, ["A", "B1", "B2", "B5", "B1", "B2", "B4"]
                                 + (["B3"] if b[1] else []))
        self.assertEqual(self.graph, build()[1])

    def test_shared_binding_error(self):
        bad = wrong_binding(self.body)
        cells = [1, 99]
        args = View(cells, 0, 1), View(cells, 1, 1), 3
        for body, result in [(bad, 0), (self.body, 1)]:
            actual = compare({"mark": body}, {"mark": lower.lower(body)}, "mark", args, cells)
            self.assertEqual(actual, (result, [2], [1, 2]))

    def test_argument_timing(self):
        source = (Path(__file__).resolve().parents[1] / "programs/arguments.toy").read_text(encoding="utf-8")
        functions, errors = compile_text(source)
        self.assertFalse(errors)
        graphs = {name: lower.lower(body) for name, body in functions.items()}
        for x in (0, 7, 11, -3):
            cells = [x]
            self.assertEqual(compare(functions, graphs, "scalar", [x], None), (x, [], None))
            self.assertEqual(compare(functions, graphs, "shared", [View(cells, 0, 1)], cells),
                             (x, [], [7]))
            self.assertEqual(cells, [x])


if __name__ == "__main__":
    unittest.main()
