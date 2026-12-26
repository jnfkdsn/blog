"""The structural verifier, analysis oracles and behavioral comparisons are separate."""
import unittest
from itertools import product

from common import HI, LO, View, compare, deepcopy, definition, module, observe, verify
import control
import lab
import numbering
import predicates
import propagation as cp

XS = (LO, -1, 0, 1, 99, 100, 127, 128, HI-1, HI)
BITS = (False, True)


def examples(n):
    if n in ("wait", "useless"):
        # Never use a timeout as evidence of nontermination.
        return [(False,)] if n == "wait" else [(False, 3)]
    if n in ("same", "differ", "choose"):
        return [(b,) for b in BITS]
    if n in ("gate", "corner"):
        return [(x,) for x in XS]
    if n in ("twins", "apart", "again"):
        return [(x,) for x in range(-2, 10)]
    if n == "two":
        return list(product(BITS, BITS, XS))
    if n == "touch":
        return [(View([], 0, 0),), (View([42], 0, 1),)]
    if n in ("changed", "caller"):
        empty, some = View([], 0, 0), View([22], 0, 1)
        return [lab.pair(True), lab.pair(False), (empty, some), (some, empty)]
    if n == "unchanged":
        return list(product([View([], 0, 0), View([42], 0, 1)], BITS))
    if n == "reread":
        a, b = View([], 0, 0), View([42], 0, 1)
        return [(*args, c) for args in [lab.pair(True), lab.pair(False), (a,b), (b,a)] for c in BITS]
    if n == "unused":
        return list(product([View([], 0, 0), View([7], 0, 1)], XS))
    if n in ("route", "later", "exact"):
        return [()]
    return list(product(BITS, XS))


class WorkedExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fns, cls.ir = module()

    def check(self, n, result):
        compare(n, self.fns[n], self.ir[n], result, examples(n), program=self.ir)

    def test_all_edges(self):
        for n, ir in self.ir.items():
            params = self.fns[n].params
            env = cp.environments(ir, params)
            projected = cp.solve(ir, params, conditional=False)
            for b, block in ir.graph.items():
                for v in list(ir.phis[b]) + [definition(i) for i in block if definition(i)]:
                    self.assertIs(type(env[b][v]), type(projected.values[v]))
                    self.assertEqual(env[b][v], projected.values[v])

    def test_schedules(self):
        for n, ir in self.ir.items():
            p = self.fns[n].params
            dense, edges, count, _ = cp.reference(ir, p)
            self.assertEqual((dense, edges), cp.analyze(ir, p))
            visits = [count]
            for stack in BITS:
                r = cp.solve(ir, p, stack=stack)
                self.assertEqual(edges, r.edges)
                self.assertEqual(dense, r.values)
                self.assertEqual({v: type(x) for v, x in dense.items()},
                                 {v: type(x) for v, x in r.values.items()})
                self.assertNotIn("complete pending branches", r.log)
                visits.append(r.visits)
            if n == "later":
                self.assertEqual(visits, [15, 10, 14])

    def test_conditional_phi(self):
        self.assertEqual(cp.solve(self.ir["route"], {}).values["v1.1"], 7)
        self.assertIs(cp.solve(self.ir["route"], {}, conditional=False).values["v1.1"], cp.MANY)
        self.assertEqual(cp.solve(self.ir["same"], {"v0"}).values["v1.1"], 7)
        self.assertIs(cp.solve(self.ir["differ"], {"v0"}).values["v1.1"], cp.MANY)

    def test_omitted_events(self):
        fn, ir = lab.delayed()
        self.assertIs(cp.solve(ir, fn.params).values["v"], cp.MANY)
        self.assertEqual(cp.solve(ir, fn.params, omit="edge").values["v"], 0)
        self.assertEqual(observe("d", ir, (False,))[0][0], 1)
        bad = cp.solve(self.ir["later"], {}, stack=True, omit="value")
        self.assertIn(("B1", "B3"), bad.edges)
        self.assertEqual(bad.values["v0.1"], 0)
        self.assertIn("complete pending branches", bad.log)
        self.assertEqual(observe("later", self.ir["later"], ())[0][0], 2)

    def test_pruning(self):
        for n, ir in self.ir.items():
            self.check(n, cp.simplify(self.fns[n], ir))
        edited = cp.simplify(self.fns["route"], self.ir["route"])
        self.assertNotIn("B4", edited.graph)
        self.assertFalse(edited.phis["B3"])
        self.assertEqual(edited.graph["B5"][-1], ("ret", 8))

    def test_checked_arithmetic(self):
        self.assertIs(cp.fold("add", [HI, 1]), cp.MANY)
        self.assertIs(cp.join(True, 1), cp.MANY)
        self.assertEqual(observe("exact", self.ir["exact"], ())[0][:2], ("overflow", (3,)))

    def test_guards(self):
        for n in ("gate", "corner", "again"):
            self.check(n, predicates.simplify(self.fns[n], self.ir[n], "v0"))
        at, edges = predicates.infer(self.fns["gate"], self.ir["gate"], "v0")
        self.assertEqual(at["B3"], (0, 99))
        self.assertIsNone(edges["B3", "B6"])
        at, _ = predicates.infer(self.fns["corner"], self.ir["corner"], "v0")
        self.assertEqual(at["B3"], (LO, HI))
        with self.assertRaises(ValueError):
            predicates.infer(self.fns["again"], self.ir["again"], "v1.1")

    def test_checked_place(self):
        n = "changed"
        ir = self.ir[n]
        edited = predicates.reuse_places(self.fns[n], ir)
        self.check(n, edited)
        self.assertEqual(edited.graph["B1"][2], ("load", "t5.1", "t0.1"))
        for a, b in product((-1, 99, 100, HI), repeat=2):
            views = [(View([a], 0, 1), View([b], 0, 1))]
            shared = View([a], 0, 1)
            views.append((shared, shared))
            compare(n, self.fns[n], ir, edited, views)

    def test_alias(self):
        ir = self.ir["changed"]
        bad = lab.stale(self.fns["changed"], ir)
        for shared in BITS:
            a, b = [observe("changed", x, lab.pair(shared))[0] for x in (ir, bad)]
            self.assertEqual(a[0], 2 if shared else 1)
            self.assertEqual(b[0], 1)
            self.assertEqual(a[2], b[2])

    def test_control(self):
        pd, parent, deps = control.postdom(self.ir["two"].graph)
        self.assertEqual(pd["B1"], {"B1", "B5", None})
        self.assertEqual(parent["B1"], "B5")
        self.assertEqual(deps["B3"], {("B1", "B3")})
        self.assertEqual(deps["B1"], {("A", "B1")})
        self.assertEqual(deps["B5"], {("A", "B1")})
        self.assertIsNone(parent["A"])
        with self.assertRaises(ValueError):
            control.postdom({"A": [("jump", "B")], "B": [("jump", "B")]})

    def test_deletion(self):
        for n, ir in self.ir.items():
            result, redirects = control.simplify(self.fns[n], ir)
            self.check(n, result)
            if n == "quiet":
                self.assertEqual(redirects, {"A": "B3"})
            if n in ("sound", "risk", "wait", "choose", "two", "useless"):
                self.assertFalse(redirects)
            if n == "useless":
                self.assertFalse(result.phis["B1"])
                self.assertEqual(result.graph["B2"], [("jump", "B1")])
                self.assertEqual(result.graph["B1"][-1], ir.graph["B1"][-1])

    def test_constant_then_dead_control(self):
        for n in ("same", "differ"):
            fn, ir = self.fns[n], self.ir[n]
            self.assertFalse(control.simplify(fn, ir)[1])
            edited, redirects = control.simplify(fn, cp.simplify(fn, ir))
            self.check(n, edited)
            self.assertEqual(redirects, {"A": "B3"} if n == "same" else {})

    def test_choice_of_representative(self):
        n = "siblings"
        before = self.ir[n]
        bad = deepcopy(before)
        bad.graph["B3"][-1] = ("ret", "t0.1")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            verify(self.fns[n], bad)
        a, _ = numbering.dag(self.fns[n], before, merge=True)
        self.assertEqual(a.phis["B3"]["t4.1"], {"B1": "t0.1", "B2": "t2.1"})
        b, _ = numbering.dag(self.fns["partial"], self.ir["partial"], merge=True)
        self.assertFalse(b.phis["B3"])

    def test_dag(self):
        for n, ir in self.ir.items():
            if control.has_cycle(ir.graph):
                continue
            for opts in ({"local": True}, {}, {"merge": True}):
                result, _ = numbering.dag(self.fns[n], ir, **opts)
                self.check(n, result)

    def test_load_versions(self):
        for n, ir in self.ir.items():
            if not control.has_cycle(ir.graph):
                checked = predicates.reuse_places(self.fns[n], ir)
                edited, log = numbering.reads(self.fns[n], checked)
                self.check(n, edited)
                if n in ("unchanged", "reread"):
                    first, last = log
                    self.assertEqual(first[2][:2], last[2][:2])
                    self.assertEqual(first[2] == last[2], n == "unchanged")
                    self.assertEqual(last[3], first[1] if n == "unchanged" else None)
                    if n == "reread":
                        shared = View([LO], 0, 1)
                        self.assertEqual(observe(n, edited, (shared, shared, True))[0][0], "overflow")

    def test_invoke_can_modify_a_view(self):
        fn, ir = self.fns["caller"], self.ir["caller"]
        checked = predicates.reuse_places(fn, ir)
        edited, (before, after) = numbering.reads(fn, checked)
        self.assertEqual(before[2][:2], after[2][:2])
        self.assertNotEqual(before[2][-1], after[2][-1])
        self.assertIsNone(after[3])
        for value, same_cell, expected in ((42, True, 78), (LO, True, "overflow"), (42, False, 0)):
            a = View([value], 0, 1)
            b = a if same_cell else View([value], 0, 1)
            for code in (ir, checked, edited):
                result, calls, cells = observe("caller", code, (a, b), program=self.ir)[0]
                self.assertEqual((result, calls), (expected, ()))
                self.assertEqual(cells, ((120 if same_cell else value,), (120,)))

    def test_refinement(self):
        for n, ir in self.ir.items():
            result, history, repl = numbering.refine(self.fns[n], ir)
            self.check(n, result)
            if n in ("twins", "apart"):
                self.assertEqual(len(history), 1 if n == "twins" else 4)
                self.assertEqual("v2.1" in repl, n == "twins")
                self.assertEqual(observe(n, result, (3,))[0][0], 0 if n == "twins" else 3)


if __name__ == "__main__":
    unittest.main()
