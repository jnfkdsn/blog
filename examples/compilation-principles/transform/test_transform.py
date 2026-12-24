import unittest
from graphlib import CycleError
from itertools import permutations, combinations

from orders import START, evaluate, pipeline, two_outputs
from regions import ROW, excursion, interface, schedule
from rows import evaluate as rows


class Transform(unittest.TestCase):
    def test_clients(self):
        for kind in ("source", "copy", "reuse"):
            a, b = two_outputs(kind)
            self.assertEqual(a, b)
            a[0] = 77
            self.assertEqual(b[0], 77 if kind == "reuse" else 0)

    def test_rewrites(self):
        expected = ((6, 3), (0, 6))
        for rules in permutations(("fold", "select", "lower", "split")):
            self.assertEqual(evaluate(pipeline(START, *rules)), expected)
        self.assertEqual(pipeline(START, "split", "combine"), START)
        self.assertEqual(pipeline(START, "fold", "select")[0], "library")
        self.assertEqual(pipeline(START, "split", "fold", "select", "lower")[1][0], "dots")
        z = ("affine", "x", "w", ("add", 1, -1))
        self.assertEqual(pipeline(z, "split", "fold", "zero"), ("mm", "x", "w"))

    def test_crossing_positions(self):
        ops = {**ROW, "z": ("t", "t")}
        args, out, uses = interface(ops, ("y", "t", "z"), "tmy")
        self.assertEqual(args, ("x", "b"))
        self.assertEqual(out, ("t", "y"))
        self.assertEqual(uses, [("t", "z", 0), ("t", "z", 1), ("y", "return", 0), ("t", "return", 1)])
        self.assertEqual(interface(ROW, ("y", "t"), "my")[:2], (("t",), ("y",)))

    def test_region_names(self):
        ops = {"a": ("x",), "ab": ("a",), "b": ("ab",)}
        cut = (("x", "ab"), ("a", "b"), [("a", "ab", 0), ("b", "return", 0)])
        for group in ("ab", ("a", "b"), {"a", "b"}):
            with self.subTest(group=group):
                self.assertEqual(interface(ops, ("b",), group), cut)
                self.assertEqual(excursion(ops, group), ("a", "ab", "b"))
                with self.assertRaises(CycleError):
                    schedule(ops, {"G": group})

        # One multi-character name and a mixed group, supplied as one-shot iterators.
        self.assertEqual(interface(ops, ("b",), iter(["ab"])),
                         (("a",), ("ab",), [("ab", "b", 0)]))
        self.assertEqual(schedule(ops, {"G": {"ab"}}), ("a", "G", "b"))
        self.assertFalse(excursion(ops, ["a", "ab"]))
        self.assertEqual(excursion(ops, iter("ab")), ("a", "ab", "b"))
        self.assertEqual(schedule(ops, {"G": iter(["a", "ab"])}), ("G", "b"))

    def test_invalid_region(self):
        for names in ([], ["t", "unknown"]):
            with self.assertRaises(ValueError):
                interface(ROW, ("y",), iter(names))
            with self.assertRaises(ValueError):
                excursion(ROW, iter(names))
            with self.assertRaises(ValueError):
                schedule(ROW, {"G": iter(names)})

    def test_long_path(self):
        ops = {"a": (), "b": ("a",), "c": ("b",), "d": ("c", "a")}
        self.assertEqual(excursion(ops, "ad"), ("a", "b", "c", "d"))
        with self.assertRaises(CycleError):
            schedule(ops, {"G": "ad"})

    def test_multiple_groups(self):
        ops = {"a": (), "b": ("a",), "c": (), "d": ("c",)}
        for g in ("ad", "bc"):
            self.assertFalse(excursion(ops, g))
            self.assertEqual(len(schedule(ops, {"G": g})), 3)
        with self.assertRaises(CycleError):
            schedule(ops, {"P": "ad", "Q": "bc"})
        with self.assertRaises(ValueError):
            schedule(ops, {"P": "ad", "Q": "ab"})

    def test_against_all_contiguous_orders(self):
        vertices = "abcd"
        possible = tuple(combinations(vertices, 2))
        for mask in range(1 << len(possible)):
            edges = [e for i, e in enumerate(possible) if mask & (1 << i)]
            ops = {v: tuple(a for a, b in edges if b == v) for v in vertices}
            orders = [p for p in permutations(vertices)
                      if all(p.index(a) < p.index(b) for a, b in edges)]
            for size in range(1, 5):
                for group in combinations(vertices, size):
                    ok = any(any(set(p[i:i+size]) == set(group) for i in range(5-size))
                             for p in orders)
                    self.assertEqual(not excursion(ops, group), ok)
                    if ok:
                        self.assertEqual(len(schedule(ops, {"G": group})), 5-size)
                    else:
                        with self.assertRaises(CycleError):
                            schedule(ops, {"G": group})

    def test_rows(self):
        for x, b in [([], [1]), ([[-5]], [1]), ([[2, -1, 3], [3, 0, -4]], [1, 0, -2])]:
            scores = [[v + b[j] for j, v in enumerate(row)] for row in x]
            y = [[s - max(row) for s in row] for row in scores]
            for mode in ("split", "copy", "together"):
                pair, _, adds = rows(x, b, mode, True)
                self.assertEqual(pair, (y, scores))
                self.assertEqual(adds, (2 if mode == "copy" else 1) * len(x) * len(b))
                self.assertEqual(rows(x, b, mode)[0], y)
                if x:
                    pair[0][0][0] = 99
                    self.assertEqual(pair[1], scores)
                    self.assertEqual(rows(x, b, mode)[0], y)
        for x, b in [([], []), ([[1]], [1, 2])]:
            with self.assertRaises(ValueError):
                rows(x, b, "split")


if __name__ == "__main__":
    unittest.main()
