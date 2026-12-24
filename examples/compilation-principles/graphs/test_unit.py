"""Run with python3 -m unittest test_unit from this directory."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

from layer import A, B, C, BIAS, W, build, reference
from record import Value, branch, original, pair, replay, scale_by_rows, trace
from resume import D, host, source


class Layer(unittest.TestCase):
    def test_three_loops(self):
        # Reuse each generated program with different inputs, weights and biases.
        rng = Random(381)

        def rows(m, n):
            return [[rng.randrange(-4, 5) for _ in range(n)] for _ in range(m)]

        for m, k, n in product(range(1, 4), repeat=3):
            one, two = build(m, k, n), build(m, k, n, both=True)
            for _ in range(12):
                args = rows(m, k), rows(k, n), rows(1, n)[0]
                before = deepcopy(args)
                t, y = reference(*args)
                self.assertEqual(one(*args), y)
                self.assertEqual(two(*args), (t, y))
                self.assertEqual(args, before)
            self.assertEqual((one.calls, two.calls), (12, 12))

    def test_distinct_results(self):
        both = build(2, 3, 2, True)
        ta, ya = both(A, W, BIAS)
        tc, yc = both(C, W, BIAS)
        self.assertEqual(ya, yc)
        self.assertEqual((ta[1][1], tc[1][1]), (-3.5, -5.5))
        ta[0][0] = 42
        yc[0][1] = 99
        self.assertEqual(ya, [[0.5, 7.5], [1.5, 0]])
        self.assertEqual(tc, [[0.5, 7.5], [1.5, -5.5]])

    def test_interface(self):
        run = build(2, 3, 2)
        for args in ((A[:1], W, BIAS), (A, W[:2], BIAS), (A, W, [0])):
            with self.assertRaises(ValueError):
                run(*args)
        self.assertEqual(run.calls, 0)
        self.assertEqual(build(1, 3, 2)(A[:1], W, BIAS), [[0.5, 7.5]])
        for m in (0, -1, True, "2"):
            with self.assertRaises(ValueError):
                build(m, 3, 2)


class Graph(unittest.TestCase):
    def test_positions_and_constants(self):
        graph = trace(pair, [[3, -2]])
        self.assertEqual(graph, ([("v1", "mul", "x", 2), ("v2", "add", "v1", "v1")],
                                 ("v2", "v1")))
        self.assertEqual(replay(graph, [[3, -2]]), ([[12, -8]], [[6, -4]]))
        gain = 2

        def scale(x):
            return x * gain

        old = trace(scale, [[3]])
        gain = 5
        self.assertEqual(replay(old, [[3]]), [[6]])
        self.assertEqual(replay(trace(scale, [[3]]), [[3]]), [[15]])

    def test_equal_graphs_with_different_shape_assumptions(self):
        one = trace(branch, [[3, -2]])
        scaled = trace(scale_by_rows, [[3, 4], [3, 4]])
        self.assertEqual(scaled, one)
        for rows in (1, 2, 3):
            x = [[3, 4] for _ in range(rows)]
            expected = [[3 * rows, 4 * rows] for _ in range(rows)]
            self.assertEqual(replay(one, x) == original(x), rows == 1)
            self.assertEqual(replay(scaled, x) == expected, rows == 2)
            self.assertEqual(replay(trace(scale_by_rows, x), x), expected)

    def test_scope(self):
        outside = Value("v1", (1, 1), [])
        for fn in (lambda x: x + outside, lambda x: outside, lambda x: x if x else x * 2):
            with self.assertRaises(TypeError):
                trace(fn, [[3]])

    def test_shape_guard_on_a_finite_domain(self):
        one = trace(branch, [[0, 0]])
        many = trace(branch, [[0, 0], [0, 0]])
        for m in (1, 2, 3):
            for cells in product((-1, 1, 2), repeat=m * 2):
                x = [cells[i:i + 2] for i in range(0, m * 2, 2)]
                y = original(x)
                self.assertEqual(replay(one if m == 1 else many, x), y)
                self.assertEqual(replay(one, x) == y, m == 1 or all(v == 1 for v in cells))

    def test_results_and_events(self):
        layer = build(2, 3, 2, True)
        self.assertEqual(layer(A, W, BIAS)[1], layer(D, W, BIAS)[1])
        for x, score in ((A, -3.5), (B, 0.5), (C, -5.5), (D, 0)):
            self.assertEqual(layer(x, W, BIAS)[0][1][1], score)
            before = ["old"]
            expected = source(x, W, BIAS, before)
            self.assertEqual(before, ["old", "scored"])
            self.assertEqual(expected[1] is None, score >= 0)
            for restart in (False, True):
                events = ["old"]
                out = host(layer, x, W, BIAS, events, restart=restart)
                self.assertEqual(out, expected)
                extra = ["scored"] if score < 0 and restart else []
                self.assertEqual(events, before + extra)


if __name__ == "__main__":
    unittest.main()
