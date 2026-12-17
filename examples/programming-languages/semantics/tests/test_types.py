"""Cross-check the claims made about a few programs, not an exhaustive safety proof."""
from pathlib import Path
import unittest

from core.big import Stuck
from core.effects import Loc, evaluate, get, put, ref, seq
from core.frames import execute
from core.inference import Infer, Scheme, TV, apply, bind, compose, erase_let, unifier
from core.terms import add, app, choice, fun, var, zero
from core.typed_steps import compatible, observe, step, value
from core.typing_rules import (
    INT, BOOL, TypingError, ann, arrow, check, lam, pair, pretty, product, ref_type, synth,
)
from types_lab import beta, factory, heap, identity, iterates, outer, partials, poly, records, twice, twice_steps, unsafe, uses


class Types(unittest.TestCase):
    def test_iteration_result_and_evaluation_count(self):
        results = {}
        for label, name, e in iterates():
            _, v, mem, _ = list(observe(e))[-1]
            results[label, name] = (v, list(mem.values()))
        for label, calls in (("twice", 2), ("discard", 3)):
            self.assertEqual(results[label, "Int"], (2, []))
            self.assertIs(results[label, "Bool"][0], True)
            self.assertEqual(results[label, "Int * Int"], (pair(1, 2), []))
            self.assertEqual(results[label, "result * calls"], (pair(2, calls), [calls]))

    def test_directions_and_scope(self):
        x = var("x")
        nested = lam("x", INT, pair(app(lam("x", BOOL, x), zero(x)), x))
        self.assertEqual(synth(nested), arrow(INT, product(BOOL, INT)))
        check(pair(identity, 3), product(arrow(BOOL, BOOL), INT))
        self.assertEqual(synth(app(ann(identity, arrow(INT, INT)), 2)), INT)
        self.assertEqual(synth(app(lam("f", arrow(INT, INT), app(var("f"), 2)), identity)), INT)
        for term in (choice(True, 7, add(1, False)), lam("x", "???", x),
                     ann(app(identity, 2), INT), ann(identity, arrow(INT, BOOL)), var("free")):
            with self.assertRaises(TypingError):
                synth(term)
        with self.assertRaises(TypingError):
            list(observe(lam("x", INT, ann(identity, arrow(INT, INT)))))

    def test_unifier(self):
        a, b, c = map(TV, range(3))
        t = product(arrow(a, b), c)
        earlier, later = {a: b}, {a: BOOL, b: INT}
        self.assertEqual(apply(compose(later, earlier), t), apply(later, apply(earlier, t)))
        self.assertEqual(apply({a: b, b: INT}, a), b)
        self.assertEqual(unifier(a, a), {})
        with self.assertRaisesRegex(TypingError, "occurs"):
            Infer().infer(fun("x", app(var("x"), var("x"))))
        with self.assertRaisesRegex(TypingError, "occurs"):
            unifier(product(a, b), product(b, arrow(a, INT)))
        typ = Infer().infer(twice)
        d = typ[1][1]
        self.assertIsInstance(d, TV)
        self.assertEqual(typ, arrow(arrow(d, d), arrow(d, d)))
        self.assertEqual(twice_steps()[-1]["candidate"], pretty(typ))

    def test_independent_parameters_after_partial_application(self):
        t = Infer(restrict=False).infer(partials)
        a, b = t[1][1], t[2][1]
        self.assertIsInstance(a, TV)
        self.assertIsInstance(b, TV)
        self.assertNotEqual(a, b)
        self.assertEqual(t, product(arrow(a, product(INT, a)), arrow(b, product(BOOL, b))))
        # The two parameters may, but need not, be instantiated alike.
        for left, right in ((INT, BOOL), (BOOL, INT), (BOOL, BOOL)):
            want = product(arrow(left, product(INT, left)), arrow(right, product(BOOL, right)))
            self.assertEqual(apply({a: left, b: right}, t), want)

    def test_shared_unknowns_and_generic_instances(self):
        self.assertEqual(Infer().infer(poly), product(INT, BOOL))
        x, k = var("x"), var("k")
        keep = fun("x", bind("k", fun("y", x), pair(app(k, 0), app(k, True))))
        typ = Infer().infer(keep)
        a = typ[1]
        self.assertIsInstance(a, TV)
        self.assertEqual(typ, arrow(a, product(a, a)))
        for term in (outer, app(fun("id", uses), identity)):
            with self.assertRaisesRegex(TypingError, "Int with Bool"):
                Infer(restrict=False).infer(term)
        alias = bind("id", app(fun("f", var("f")), identity), uses)
        self.assertEqual(Infer(restrict=False).infer(alias), product(INT, BOOL))
        with self.assertRaises(TypingError):
            Infer().infer(alias)

    def test_external_type_variables_are_distinct_from_fresh_ones(self):
        x, y = var("x"), var("y")
        for n in (0, 1, 42):
            with self.subTest(external_id=n):
                a = TV(n)
                env = {"x": Scheme((), a)}
                # λy. x has no reason to identify the type of y with that of x.
                _, arg, result = Infer().infer(fun("y", x), env)
                self.assertIsInstance(arg, TV)
                self.assertNotEqual(arg, a)
                self.assertEqual(result, a)
                # In λy. x y the external type must become the whole arrow.
                w = Infer()
                typ = w.infer(fun("y", app(x, y)), env)
                self.assertEqual(typ, w.view(a))
                self.assertEqual(typ[0], "->")
                self.assertIsInstance(typ[1], TV)
                self.assertIsInstance(typ[2], TV)
                self.assertNotEqual(typ[1], typ[2])
                with self.assertRaisesRegex(TypingError, "occurs"):
                    Infer().infer(fun("x", app(x, x)), env)

    def test_external_scheme_keeps_its_free_result_type(self):
        a, b = TV(0), TV(1)
        env = {"id": Scheme((b,), arrow(b, a))}
        # Instantiate the input twice, but share the same external result.
        w = Infer()
        typ = w.infer(uses, env)
        self.assertEqual(typ[0], "*")
        self.assertIsInstance(typ[1], TV)
        self.assertEqual(typ, product(w.view(a), w.view(a)))

    def test_one_allocation_or_two(self):
        self.assertEqual(Infer(restrict=False).infer(unsafe), BOOL)
        for term in (unsafe, factory(alias=True)):
            with self.assertRaises(TypingError):
                Infer().infer(term)
            for run in evaluate, execute:
                r = run(erase_let(term))
                self.assertEqual((r.status, len(r.store)), ("stuck", 1))
        self.assertEqual(Infer().infer(factory()), BOOL)
        for run in evaluate, execute:
            r = run(erase_let(factory()))
            self.assertEqual((r.status, len(r.store)), ("value", 2))
            self.assertIs(r.value, True)

    def test_wrong_application_and_shadowing(self):
        x = var("x")
        wrong = app(lam("x", INT, x), True)
        with self.assertRaises(TypingError):
            synth(wrong)
        _, end, final_mem = step(wrong, {})
        self.assertIs(end, True)
        self.assertTrue(value(end))
        self.assertEqual(synth(end), BOOL)
        with self.assertRaisesRegex(ValueError, "already a value"):
            step(end, final_mem)
        bad = app(lam("x", INT, add(x, 1)), True)
        with self.assertRaises(TypingError):
            synth(bad)
        _, residual, mem = step(bad, {})
        self.assertEqual(residual, add(True, 1))
        self.assertFalse(value(residual))
        with self.assertRaises(Stuck):
            step(residual, mem)
        term = app(lam("x", INT, pair(lam("y", INT, add(x, var("y"))), lam("x", BOOL, x))), 3)
        result = list(observe(term))[-1][1]
        self.assertEqual(result, pair(lam("y", INT, add(3, var("y"))), lam("x", BOOL, x)))
        self.assertEqual(list(observe(beta))[-1][1], 4)

    def test_heap_does_not_retype_a_cell(self):
        rows = list(observe(heap))
        self.assertEqual([r[0] for r in rows], ["start", "alloc", "alloc", "β", "alloc",
                                                "write", "seq", "read", "read"])
        a, b, c = map(Loc, range(3))
        self.assertEqual(rows[4][2], {a: 2, b: a, c: 7})
        self.assertEqual(rows[5][2], {a: 2, b: c, c: 7})
        self.assertEqual(rows[-1][1], 7)
        for _, _, _, sigma in rows[4:]:
            self.assertEqual(sigma, {a: INT, b: ref_type(INT), c: INT})
        for wrong in ({}, {a: True}, {a: add(1, 1)}):
            with self.assertRaises(TypingError):
                compatible(wrong, {a: INT})

    def test_cycle_after_initialization(self):
        p, u = var("p"), var("u")
        loop = seq(put(p, lam("u", INT, app(get(p), u))), app(get(p), 0))
        term = app(lam("p", ref_type(arrow(INT, INT)), loop), ref(lam("n", INT, var("n"))))
        states = observe(term)
        rows = [next(states) for _ in range(7)]
        self.assertEqual([r[0] for r in rows[-3:]], ["seq", "read", "β"])
        self.assertEqual(rows[-3][1:], rows[-1][1:])

    def test_web_data(self):
        saved = Path(__file__).resolve().parents[1] / "results" / "types.json"
        self.assertEqual(records(), saved.read_text(encoding="utf-8"))
