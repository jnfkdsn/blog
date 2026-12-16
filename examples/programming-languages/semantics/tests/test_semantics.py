"""Finite checks independent of saved examples. Python 3.10+, run python3 -m unittest."""
from functools import cache
from itertools import product
import unittest

from core.big import Closure, evaluate, outcome, readback
from examples import cases, lexical, nested, returned, shadow, sum_to
from core.small import contract, fill, split, step, trace
from core.terms import FAIL, LOOP, add, app, choice, fun, let, names, rec, show, subst, value, var


@cache
def forms(size):
    if size == 1:
        return (0, 1, False, True, FAIL, LOOP)
    result = []
    for i in range(1, size - 1):
        result.extend(add(a, b) for a, b in product(forms(i), forms(size-1-i)))
        for j in range(1, size - i - 1):
            rest = size - 1 - i - j
            result.extend(choice(a, b, c) for a, b, c in product(forms(i), forms(j), forms(rest)))
    return tuple(result)


class Semantics(unittest.TestCase):
    def check_both(self, e, state, expected=None):
        s, path = trace(e)
        self.assertEqual(s, state)
        b, answer = outcome(e)
        self.assertEqual(b, state)
        if state == "value":
            # Python treats True and 1 as equal. This language does not.
            self.assertEqual(show(path[-1]), show(expected))
            self.assertEqual(show(answer), show(expected))
        return path

    def test_all_six_nodes(self):
        counts = {}
        for size in range(1, 7):
            for e in forms(size):
                s, path = trace(e, limit=10)
                counts[s] = counts.get(s, 0) + 1
                r, v = outcome(e)
                self.assertEqual(s, r, show(e))
                if s == "value":
                    self.assertEqual(show(path[-1]), show(v))
                if s == "limit":
                    # Each finite reduction in this fragment shrinks the term except loop.
                    self.assertEqual(show(path[-1]), show(path[-2]))
                    self.assertEqual(split(path[-1])[1], LOOP)
                for t in path:
                    frames, part, result = split(t)
                    self.assertEqual(show(fill(frames, part)), show(t))
                    if value(t) or t == FAIL:
                        self.assertIsNone(result)
        self.assertEqual(counts, {"value": 504, "stuck": 2812, "error": 1927, "limit": 1927})

    def test_budgets_count_different_things(self):
        identity = fun("x", var("x"))
        expr = 0
        for _ in range(54):
            expr = app(identity, expr)
        status, path = trace(expr)
        self.assertEqual((status, len(path) - 1, path[-1]), ("value", 54, 0))
        self.assertEqual(outcome(expr, budget=162), ("limit", None))
        self.assertEqual(outcome(expr, budget=163), ("value", 0))

    def test_strict_and_guarded(self):
        self.check_both(choice(False, LOOP, 2), "value", 2)
        self.check_both(choice(1, FAIL, 3), "stuck")
        self.check_both(add(True, FAIL), "error")
        self.check_both(add(add(1, True), FAIL), "stuck")
        self.check_both(add(LOOP, FAIL), "limit")
        self.assertEqual(self.check_both(cases["error"], "error"), [add(1, add(2, FAIL)), add(1, FAIL), FAIL])
        self.assertIs(step(choice(True, False, FAIL)), False)
        self.assertIsNone(step(True))
        self.assertEqual(trace(add(1, 2), 0)[0], "limit")
        self.assertEqual(trace(add(1, 2), 1)[0], "value")

    def test_beta_requires_a_value(self):
        ignore = fun("x", 7)
        for fn in (ignore, rec("f", "x", 7)):
            for arg in (LOOP, FAIL, add(1, 2), var("free")):
                self.assertIsNone(contract(app(fn, arg)))
            for arg in (0, False, fun("z", var("z"))):
                self.assertEqual(contract(app(fn, arg)), 7)
        self.assertEqual(step(app(ignore, LOOP)), app(ignore, LOOP))
        self.assertEqual(step(app(ignore, FAIL)), FAIL)
        self.assertEqual(step(app(ignore, add(1, 2))), app(ignore, 3))

    def test_capture_under_repeated_binders(self):
        x, y = var("x"), var("y")
        inner = fun("y", add(x, y))
        self.assertEqual(subst(inner, {"x": y}), fun("y'", add(y, var("y'"))))
        self.assertEqual(subst(inner, {"y": x}), inner)
        self.assertEqual(subst(x, {"x": y, "y": 8}), y)
        e = fun("y", add(x, fun("y'", add(y, fun("y", y)))))
        expected = fun("y''", add(y, fun("y'", add(var("y''"), fun("y", y)))))
        self.assertEqual(subst(e, {"x": y}), expected)
        self.assertEqual(names(expected), {"y"})
        self.assertEqual(names(let("x", x, x)), {"x"})

    def test_environments(self):
        self.check_both(shadow, "value", 3)
        self.check_both(lexical, "value", 12)
        self.assertEqual(evaluate(shadow, dynamic=True), 11)
        self.assertEqual(evaluate(lexical, dynamic=True), 20)
        self.check_both(returned, "value", fun("y", add(2, var("y"))))
        self.assertIsInstance(evaluate(returned), Closure)
        self.check_both(app(returned, 5), "value", 7)
        self.check_both(app(fun("u", 7), FAIL), "error")
        self.check_both(app(fun("u", 7), LOOP), "limit")
        self.check_both(app(4, 3), "stuck")

    def test_nested_readback(self):
        inner = fun("y", add(2, var("y")))
        closed = fun("z", app(inner, add(10, var("z"))))
        outer = evaluate(nested)
        self.assertEqual(outer.env["x"], 10)
        self.assertEqual(outer.env["f"].env["x"], 2)
        self.assertEqual(readback(outer.env["f"]), inner)
        self.assertEqual(readback(outer), closed)
        self.assertEqual(names(readback(outer)), set())
        self.check_both(nested, "value", closed)
        for arg in (-3, 0, 1, 10):
            self.check_both(app(nested, arg), "value", 12 + arg)
            self.check_both(app(closed, arg), "value", 12 + arg)

    def test_dynamic_return(self):
        # Looking at an intermediate function must not close over the old x.
        tag, code = outcome(returned, dynamic=True)
        self.assertEqual(tag, "value")
        self.assertEqual(names(code), {"x"})
        self.assertEqual(evaluate(returned, dynamic=True).env, {})
        for program in (app(returned, 5), app(code, 5)):
            self.assertEqual(outcome(program, dynamic=True), ("stuck", None))
            self.assertEqual(outcome(program, env={"x": 10}, dynamic=True), ("value", 15))
        self.assertEqual(outcome(app(returned, 5)), ("value", 7))

    def test_function_arguments(self):
        x, y, f = map(var, ("x", "y", "f"))
        for a, b, c in product(range(-2, 3), repeat=3):
            expr = let("x", a, let("f", fun("y", add(x, y)), let("x", b, app(f, add(x, c)))))
            self.check_both(expr, "value", a+b+c)
            inner = let("x", a, let("f", fun("y", add(x, y)), fun("x", app(f, x))))
            self.check_both(app(inner, b), "value", a+b)
            self.check_both(inner, "value", readback(evaluate(inner)))
        self.check_both(cases["omega"], "limit")

    def test_recursive(self):
        for n in range(9):
            self.check_both(app(sum_to, n), "value", n*(n+1)//2)
        self.check_both(cases["spin"], "limit")
        self.assertEqual(show(step(cases["spin"])), show(cases["spin"]))
        x, f, y = map(var, ("x", "f", "y"))
        loop = rec("f", "x", app(f, add(x, y)))
        self.assertEqual(names(subst(loop, {"y": app(f, x)})), {"f", "x"})
        self.assertEqual(subst(loop, {"f": 0, "x": 0}), loop)
