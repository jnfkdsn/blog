"""Regression tests for the worked examples, not answers to the independent task."""
from itertools import product
import unittest

from support import LO, HI, examples, execute, View, deepcopy
from sites import graph, shapes, Plan, trial
import edges
import lazy
import factored
import hoist
import strength
import live


def seen(ir, *args):
    return execute(ir, *args)[0]


class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fn, cls.ir = examples()

    def test_liveness_at_call(self):
        rows = live.variants()
        for name, ir in rows.items():
            expected = {"i.3", "v3", "h.2" if name == "earliest" else "v0"}
            left = {"i.3", "v3", "v0" if name == "original" else "h.2"}
            self.assertEqual(live.at_call(ir), (expected, expected, left))
            for c, d, n in ((True, False, 4), (False, True, 3), (False, False, 1)):
                args = 8, c, d, 2
                result, _, path = trial(rows["original"], *args)
                self.assertEqual(trial(ir, *args), (result, n if name == "original" else 1, path))

    def test_completion(self):
        for name in ("siblings", "partial"):
            old = self.ir[name]
            new = edges.complete(self.fn[name], old, "B3")
            for c, x in product([True, False], [LO, -1, 0, HI-1, HI]):
                self.assertEqual(seen(old, c, x), seen(new, c, x))
            self.assertEqual(execute(new, True, 8)[1]["add"], 1)
        new = edges.complete(self.fn["partial"], self.ir["partial"], "B3")
        bad = edges.complete(self.fn["partial"], self.ir["partial"], "B3", fault="before")
        self.assertEqual(seen(bad, False, HI), ("overflow", (), ()))
        self.assertEqual(seen(new, False, HI), ("overflow", (HI,), ()))
        bad.graph["B2"][:2] = reversed(bad.graph["B2"][:2])
        self.assertEqual(bad, new)

    def test_critical(self):
        fn, ir = edges.critical()
        out = edges.complete(fn, ir, "J")
        self.assertEqual(len(out.phis["J"]), 2)
        for operands in out.phis["J"].values():
            self.assertEqual(set(operands), {"L", "R_J"})
        for args in product((True, False), (LO, 8, HI), (True, False)):
            self.assertEqual(seen(ir, *args), seen(out, *args))
        bad = edges.complete(fn, ir, "J", fault="both")
        self.assertEqual(seen(out, False, HI, False), (-1, (HI,), ()))
        self.assertEqual(seen(bad, False, HI, False), ("overflow", (HI,), ()))

    def test_placement(self):
        for name, g in shapes().items():
            original = Plan(set(), set()).prepare(g)
            a = lazy.solve(g)[0]
            b = factored.solve(g)[0]
            self.assertEqual(a, b, name)
            edited = a.prepare(g)
            for args in product([LO, 8, HI-1], [False, True], [False, True], [-1, 0, 1, 3]):
                r, c, _ = trial(original, *args)
                s, d, _ = trial(edited, *args)
                self.assertEqual(r, s)
                self.assertLessEqual(d, c)
            with self.assertRaises(ValueError):
                trial(edited, HI, True, False, 0)

    def test_mixed(self):
        g = shapes()["mixed"]
        plan, facts, _ = lazy.solve(g)
        self.assertEqual(facts["first"], {"P", "RJ", "W"})
        self.assertEqual(facts["latest"], {"L", "RJ", "W"})
        self.assertEqual(plan, Plan({"L", "RJ"}, {"L", "U", "B"}))
        with self.assertRaises(ValueError):
            Plan({"L"}, {"B", "U"}).prepare(g)
        self.assertEqual(trial(plan.prepare(g), 8, True, True, 2)[:2],
                         ((2, (-1, 9, 9, 9, 9), ()), 1))

    def test_loop(self):
        for name, save in [("exit-use", {"AH"}), ("zero-trip", set())]:
            g = shapes()[name]
            self.assertEqual(lazy.solve(g)[0].save, save)
            self.assertEqual(factored.solve(g)[0].save, save)

    def test_propagation(self):
        _, facts, _, _ = factored.solve(shapes()["bypass"])
        self.assertFalse(facts["can"])
        _, facts, _, _ = factored.solve(shapes()["wait"])
        self.assertEqual(facts["later"], {"J"})
        self.assertEqual(facts["insert"], {"JM"})

    def test_transitive_will(self):
        from lab import direct_only
        g = shapes()["relay"]
        plan, facts, incoming, _ = factored.solve(g)
        self.assertFalse(any(real for _, real in incoming["M"].values()))
        self.assertEqual(facts["will"], {"J", "M"})
        self.assertEqual(facts["insert"], {"CJ", "LM"})
        fast = trial(plan.prepare(g), 8, False, False, 0)
        slow = trial(direct_only(g, incoming), 8, False, False, 0)
        self.assertEqual(fast[0], slow[0])
        self.assertEqual((fast[1], slow[1]), (1, 2))

    def test_extra_work_on_bypass(self):
        g = shapes()["bypass"]
        chosen = lazy.solve(g)[0].prepare(g)
        extra = Plan({"L", "RJ"}, {"L", "U"}).prepare(g)
        for c, d, want in [(True, True, (2, 1)), (False, False, (0, 1))]:
            p = trial(chosen, 8, c, d, 0)
            q = trial(extra, 8, c, d, 0)
            self.assertEqual(p[0], q[0])
            self.assertEqual((p[1], q[1]), want)

    def test_rejected_phi_still_kills(self):
        g = graph({"A": ("v1", "L", "R"), "L": ("Z",), "R": ("Z",), "Z": ()},
                  use="AZ", kill="LR")
        for plan in (lazy.solve(g)[0], factored.solve(g)[0]):
            self.assertEqual(plan, Plan(set(), set()))
            self.assertEqual(trial(plan.prepare(g), 8, False, False, 0)[0][1], (9, 1))

    def test_preheader(self):
        fn, ir = hoist.two_latches()
        out, pre, waves = hoist.move(fn, ir, "H")
        self.assertEqual(list(map(len, waves)), [1, 1])
        self.assertEqual(hoist.loops(out)["H"],
                         ({"L", "R"}, {"H", "B", "L", "R"}, {pre}, {("H", "Z")}))
        for args in product([False, True], [-2, 0, 1, 4], [LO, 8, HI]):
            self.assertEqual(seen(ir, *args), seen(out, *args))

    def test_short_prefix(self):
        for key, x, err in [("ordered", HI, "overflow"), ("access", View([], 0, 0), "bounds")]:
            src = self.ir[key]
            out = hoist.move(self.fn[key], src, "B1")[0]
            bad = hoist.move(self.fn[key], src, "B1", fault="speculate")[0]
            self.assertEqual(out, src)
            self.assertEqual(seen(out, 0, x)[:2], (0, ()))
            self.assertEqual(seen(out, 1, x)[:2], (err, (0,)))
            for n in [0, 1]:
                self.assertEqual(seen(bad, n, x)[:2], (err, ()))

    def test_read(self):
        a = View([7], 0, 1)
        fn, src = hoist.rotated()
        out = hoist.move(fn, src, "B")[0]
        self.assertEqual(execute(out, 3, a)[1]["load"], 1)
        for x, n in product([a, View([], 0, 0)], [0, 1, 3]):
            self.assertEqual(seen(out, n, x), seen(src, n, x))
        fn, src = hoist.rotated(True)
        out = hoist.move(fn, src, "B")[0]
        bad = hoist.move(fn, src, "B", fault="alias")[0]
        for b, n in product([a, View([7], 0, 1), View([], 0, 0)], [0, 1, 3]):
            self.assertEqual(seen(out, n, a, b), seen(src, n, a, b))
            self.assertEqual(seen(src, n, a, b), seen(self.ir["rewrite"], n, a, b))
        self.assertEqual(seen(out, 3, a, a)[1], (7, 0, 1))
        self.assertEqual(seen(bad, 3, a, a)[1], (7, 7, 7))

    def test_first_and_last(self):
        fn, src = self.fn["stride"], self.ir["stride"]
        top = (HI - 1)//3
        out = strength.reduce(fn, src)
        self.assertEqual(seen(out, HI, HI), (HI, (), ()))
        self.assertEqual(seen(strength.reduce(fn, src, fault="first"), HI, HI)[0], "overflow")
        self.assertEqual(seen(out, top, top+1)[:2], (top+1, (HI,)))
        bad = strength.reduce(fn, src, fault="last")
        self.assertEqual(seen(bad, top, top+1)[:2], ("overflow", (HI,)))
        self.assertEqual(seen(out, -715827883, -715827882)[0], "overflow")
        self.assertEqual(execute(out, 0, 4)[1]["mul"], 1)
        for start in (LO, LO//3, LO//3+1, -3, 0, top-1, top, HI):
            for n in range(start, min(start+7, HI+1)):
                self.assertEqual(seen(out, start, n), seen(src, start, n))

    def test_exits(self):
        for a, b in [(1, 0), (2, HI), (3, 1), (HI, 1)]:
            fn, src = strength.source_with_exit(a, b)
            out = strength.reduce(fn, src)
            for args in product(range(-3, 4), range(-3, 5), [-2, 1, 4]):
                self.assertEqual(seen(src, *args), seen(out, *args))
        fn, src = strength.source_with_exit()
        bad = strength.reduce(fn, src, fault="stale")
        self.assertEqual(seen(src, 2, 5, 9)[0], 5)
        self.assertEqual(seen(bad, 2, 5, 9)[0], 4)

    def test_reject(self):
        for a, b in [(-1, 0), (0, 1), (2, -1)]:
            with self.assertRaises(ValueError):
                strength.reduce(*strength.source_with_exit(a, b))
        changed = deepcopy(self.ir["stride"])
        inst = changed.graph["B2"][3]
        changed.graph["B2"][3] = (*inst[:-1], 2)
        with self.assertRaises(ValueError):
            strength.reduce(self.fn["stride"], changed)


if __name__ == "__main__":
    unittest.main()
