"""Small independent predictions, relation checks and differential tests."""
from itertools import product
import unittest

from core.big import Closure, outcome
from core.effects import Loc, UNIT, checked, emit, evaluate, get, handle, put, raise_, ref, seq
from core.frames import execute
from core.terms import FAIL, LOOP, add, app, choice, fun, let, rec, var, zero
from effects import cases, p


def canon(v, start=0):
    if isinstance(v, Loc):
        return ("location", v.number - start)
    if isinstance(v, Closure):
        return ("closure", v.code, {k: canon(x, start) for k, x in v.env.items()})
    return type(v).__name__, v


def observed(r, start=0):
    return (r.status, canon(r.value, start),
            {canon(l, start): canon(v, start) for l, v in r.store.items()}, r.events)


class Effects(unittest.TestCase):
    def predict(self, term, status, value, contents=(), events=()):
        for ev in evaluate, execute:
            r = ev(term)
            self.assertEqual((r.status, canon(r.value), list(map(canon, r.store.values())), r.events),
                             (status, canon(value), list(map(canon, contents)), list(events)))

    def test_sharing(self):
        self.predict(cases["share"], "value", 17, [7, 10])
        self.predict(cases["copy"], "value", 12, [2, 7, 10])
        self.predict(cases["left"], "value", 9, [7])
        self.predict(cases["right"], "value", 14, [7])
        self.predict(cases["target"], "value", UNIT, [5])
        self.predict(cases["argument"], "value", 9, [9])

    def test_counter_allocation(self):
        for name in ("outer-one", "outer-two", "one"):
            self.predict(cases[name], "value", 3, [2])
        for name in ("call-one", "call-two"):
            self.predict(cases[name], "value", 2, [1, 1])
        self.predict(cases["two"], "value", 2, [1, 1])

    def test_renaming(self):
        self.predict(cases["ref-ref"], "value", Loc(1), [2, Loc(0)])
        for term in [*cases.values(), let("p", ref(1), fun("u", get(p))), ref(ref(5))]:
            a = evaluate(term)
            self.assertEqual(observed(a), observed(execute(term, start=41), 41))

    def test_shallow_copy(self):
        q = var("q")
        t = let("p", ref(ref(1)), let("q", ref(get(p)),
                seq(put(get(q), 6), get(get(p)))))
        self.predict(t, "value", 6, [6, Loc(0), Loc(0)])

    def test_abort(self):
        self.predict(cases["rescue"], "value", 9, [7], [7])
        self.predict(cases["nested"], "value", 13)
        self.predict(cases["escape"], "value", 7)
        self.predict(cases["late"], "raised", 7)
        self.predict(cases["scope"], "value", 5)
        self.predict(cases["fail"], "error", None, events=[3])
        self.predict(cases["right-raise"], "value", 2)
        self.predict(cases["stuck"], "stuck", None)
        self.predict(cases["right-fail"], "error", None)
        self.predict(handle(raise_(True), "e", 2), "stuck", None)
        self.predict(raise_(raise_(-1)), "raised", -1)
        self.predict(handle(5, "k", emit(7)), "value", 5)

    def test_escape_during_initialization_or_assignment(self):
        self.predict(ref(raise_(1)), "raised", 1)
        self.predict(put(raise_(1), emit(4)), "raised", 1)
        self.predict(let("p", ref(1), put(p, seq(put(p, 2), raise_(4)))), "raised", 4, [2])
        self.predict(put(4, emit(2)), "stuck", None, events=[2])
        self.predict(let("p", ref(0), put(3, seq(put(p, 7), 1))), "stuck", None, [7])

    def test_bounds_and_divergent_prefixes(self):
        self.predict(cases["guard"], "value", 5)
        self.predict(cases["early"], "error", None)
        self.predict(checked(-2147483648, -1), "error", None)
        self.predict(checked(-2147483648, 0), "value", -2147483648)
        self.predict(checked(2147483648, -1), "stuck", None)
        self.predict(cases["prefix"], "limit", None, events=[3])
        self.predict(cases["lost"], "limit", None)
        for ev in evaluate, execute:
            self.assertEqual(ev(cases["cycle"]).status, "limit")

    def test_old_language(self):
        n = var("n")
        count = rec("f", "n", choice(zero(n), 1, add(1, app(var("f"), add(n, -1)))))
        for t in (app(count, 3), add(True, FAIL), app(7, False), choice(0, FAIL, 7), LOOP):
            status, value = outcome(t)
            self.predict(t, status, value)

    def test_exchange(self):
        for a, b in product(range(-2, 3), repeat=2):
            for shared in (False, True):
                q = var("q")
                for reverse in (False, True):
                    left, right = put(p, a), put(q, b)
                    if reverse:
                        left, right = right, left
                    t = let("p", ref(0), let("q", p if shared else ref(0),
                            seq(left, seq(right, add(get(p), get(q))))))
                    if shared:
                        last = a if reverse else b
                        self.predict(t, "value", 2*last, [last])
                    else:
                        self.predict(t, "value", a+b, [a, b])

    def test_two_evaluators(self):
        choices = [0, True, p, get(p), ref(4), put(p, 8), raise_(9), FAIL, emit(7),
                   app(fun("ignored", get(p)), put(p, 4)), seq(emit(1), raise_(3))]
        for a, b, op in product(choices, choices, (seq, add, checked, app, put, lambda x, y: handle(x, "k", y))):
            t = let("p", ref(1), op(a, b))
            self.assertEqual(observed(evaluate(t)), observed(execute(t)), repr(t))


if __name__ == "__main__":
    unittest.main()
