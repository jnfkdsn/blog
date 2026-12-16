"""Independent behavior checks for the AST-to-CFG example. Run with python3 -m unittest."""
import unittest

from toycc.ir import paths
from experiments.control_flow import inputs
from toycc.frontend import tree
from experiments.control_flow.inputs import CHOOSE, GUARDED, GUARD, SCAN
from toycc.ir.lower import check, lower


class Translation(unittest.TestCase):
    def compare(self, src, c, x, expected):
        code = tree.bind(src)
        graph = lower(code)
        self.assertEqual(tree.run(code, c, x), expected)
        self.assertEqual(paths.run(graph, v0=c, v1=x)[:2], expected)

    def test_identity_and_scope(self):
        for kind, result in [("var", 10), ("assign", 7)]:
            src = inputs.source((3, kind, "x", 7))
            self.compare(src, False, 10, (10, []))
            self.compare(src, True, 10, (result, [7]))
        src = inputs.source((3, "var", "x", ("+", "x", 1)))
        self.compare(src, True, 10, (10, [11]))
        expr = tree.bind(src)[0].args[1][0].args[1]
        self.assertEqual((expr.ty, expr.line, expr.args[0].args), ("i32", 3, (1,)))

    def test_terminated_arms(self):
        src = [(1, "if", "c", [(2, "return", 1)], [(3, "return", 2)]),
               (4, "discard", ("outside", 99))]
        self.assertEqual(len(lower(tree.bind(src))), 3)
        for c in [False, True]:
            self.compare(src, c, 0, (1 if c else 2, []))
            early = [(1, "if", "c", [], [(2, "return", "x")]),
                     (3, "return", ("outside", "x"))]
            self.compare(early, c, 10, (10, [10] if c else []))

    def test_short_circuit_as_value(self):
        for op in ["&&", "||"]:
            for c in [True, False]:
                for x in [0, 1]:
                    src = [(1, "assign", "c", (op, "c", GUARD[2])),
                           (2, "if", "c", [(3, "return", 1)]), (4, "return", 0)]
                    use_rhs = c if op == "&&" else not c
                    self.compare(src, c, x, (x if use_rhs else int(c), [x] if use_rhs else []))

    def test_order_and_overflow(self):
        maximum, minimum = 2**31 - 1, -(2**31)
        self.compare(CHOOSE, False, maximum, (maximum, []))
        self.compare(CHOOSE, True, maximum, ("overflow", []))
        self.compare([(1, "return", ("+", "x", -1))], True, minimum, ("overflow", []))
        left, right = ("outside", 3), ("+", "x", 1)
        for a, b, expected in [(left, right, [3]), (right, left, [])]:
            self.compare([(1, "return", ("+", a, b))], True, maximum, ("overflow", expected))
        # Implementing a > b as b < a must keep the evaluation order of the calls.
        condition = (">", ("outside", 2), ("outside", 1))
        self.compare([(1, "if", condition, [(2, "return", 1)]), (3, "return", 0)],
                     True, 0, (1, [2, 1]))
        for c in [True, False]:
            self.compare(GUARDED, c, 0, (0, [0] if c else []))

    def test_loop_exits(self):
        for x in range(-1, 8):
            end = max(0, min(4, x))
            self.compare(SCAN, False, x, (end, [i for i in (1, 3) if i <= end]))
        inner = [(4, "var", "j", 0), (5, "while", ("<", "j", 3), [
            (6, "assign", "j", ("+", "j", 1)),
            (7, "if", ("<", "j", 2), [(7, "continue")]),
            (8, "discard", ("outside", "j")), (9, "break")])]
        src = [(1, "var", "i", 0), (2, "while", ("<", "i", 2), [
            (3, "assign", "i", ("+", "i", 1)), *inner,
            (10, "if", "c", [(10, "return", "i")]),
            (11, "discard", ("outside", "i"))]), (12, "return", "i")]
        self.compare(src, False, 0, (2, [2, 1, 2, 2]))
        self.compare(src, True, 0, (1, [2]))

    def test_rejections(self):
        for src in [[], [(1, "if", "c", [(1, "return", 7)])],
                    [(1, "while", "c", [(2, "return", 1)])]]:
            with self.assertRaisesRegex(ValueError, "missing return"):
                lower(tree.bind(src))
        for op in ["break", "continue"]:
            with self.assertRaisesRegex(ValueError, "outside loop"):
                tree.bind([(1, op)])
        with self.assertRaisesRegex(ValueError, "unknown name"):
            tree.bind([(1, "return", 1), (2, "return", "z")])
        for block in [[], [("jump", "missing")], [("br", "v0", "A")],
                      [("ret", 1), ("ret", 2)]]:
            with self.assertRaises(ValueError):
                check({"A": block})

    def test_bad_graph_can_pass_structure_checks(self):
        graph = lower(tree.bind(GUARDED))
        graph["A"].insert(0, graph["B3"].pop(0))
        check(graph)
        self.assertEqual(paths.run(graph, v0=False, v1=10)[:2], (0, [10]))
        self.assertEqual(tree.run(tree.bind(GUARDED), False, 10), (0, []))


if __name__ == "__main__":
    unittest.main()
