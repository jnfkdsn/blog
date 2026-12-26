import unittest
from itertools import product

import clone
import contexts
import effects
import graph
import ifds
import resume
import values
from inputs import compile_files, run


class Summaries(unittest.TestCase):
    def test_relative(self):
        fs, bodies = compile_files("../memory/gather.toy", "effects.toy")
        rows, trace = effects.solve(fs, bodies)
        self.assertEqual(rows["relay"], {("W", 1, 0)})
        self.assertEqual(rows["watch"], set())
        self.assertEqual(rows["gather"], {("R", 0, "*"), ("R", 1, 0), ("W", 2, 0)})
        self.assertEqual(rows["ping"], rows["pong"])
        self.assertEqual([(len(r["ping"]), len(r["pong"])) for r in trace if "ping" in r],
                         [(2, 0), (2, 2), (4, 2), (4, 4), (4, 4)])

    def test_open(self):
        fs, bodies = compile_files("../memory/gather.toy", "effects.toy")
        expected = effects.solve(fs, bodies)[0]
        del bodies["put"]
        opaque = effects.solve(fs, bodies)[0]
        self.assertIsNone(opaque["gather"])
        self.assertIsNone(opaque["relay"])
        self.assertEqual(effects.solve(fs, bodies, {"put": {("W", 0, 0)}})[0], expected)
        with self.assertRaises(ValueError):
            effects.solve(fs, bodies, {"put": {("W", 1, 0)}})

    def test_discover(self):
        self.assertEqual(graph.discover(graph.BASE)[0], {("A", "keep"), ("B", "next")})
        code = graph.BASE+graph.EXTRA
        self.assertEqual(graph.discover(reversed(code))[0],
                         {("A", "keep"), ("C", "keep"), ("B", "next"), ("B", "twice")})

    def test_paths(self):
        witness = ("afterB", 0, ())
        self.assertEqual(contexts.paths(False)[witness], ("A", "in", "out", "afterB"))
        self.assertNotIn(witness, contexts.paths())
        self.assertIn(("in", 1, ("B",)), contexts.paths())

    def test_suffix(self):
        for n, k in product(range(5), [None, 0, 1, 2, 4, 5]):
            merged = k is not None and n >= k
            self.assertEqual(contexts.forwarders(n, k)[1],
                             {s: {0, 1} if merged else {i} for i, s in enumerate("AB")})

    def test_returns(self):
        exact = {(x, y) for x in range(8) for y in range(8) if x % 2 == y % 2}
        self.assertEqual(graph.returns(), (exact, [8, 16, 24, 32]))
        self.assertEqual(graph.returns(False), (set(), []))
        for k in (None, 0, 1, 2, 5, 9):
            for x, s in enumerate("AB"):
                self.assertEqual(contexts.recursive(k)[1][s],
                                 {y for z, y in exact if z == x} if k is None else set(range(8)))


class Tabulation(unittest.TestCase):
    def test_both_orders(self):
        trace = []
        result, _, _, _ = ifds.tabulate(ifds.chain(), trace=trace)
        self.assertEqual(result["done"], {"v"})
        self.assertEqual([t for t in trace if t[3] != ifds.ZERO],
                         [("new summary", "A", ifds.ZERO, "raw", "u"),
                          ("old summary", "B", ifds.ZERO, "u", "v")])

    def test_source(self):
        for base, source in product((False, True), repeat=2):
            p = ifds.relay(base=base, source=source)
            answer = ifds.tabulate(p)
            self.assertEqual(answer, ifds.tabulate(p, lifo=True))
            result, paths, end, _ = answer
            self.assertEqual(result["entry"], {"p"})
            self.assertEqual(result["done"], {"raw", "a", "b"} if source else
                             {"raw", "a"} if base else set())
            self.assertEqual((ifds.ZERO, "done", ifds.ZERO) in paths, base or source)
            self.assertEqual("ret" in end.get(("relay", ifds.ZERO), set()), source)

    def test_zero(self):
        with self.assertRaises(ValueError):
            ifds.Program({"x"}, {"main": ("in", "out", {
                "in": (("out", ifds.relation(send=[("x", ifds.ZERO)])),), "out": ()})})

    def test_reserved_and_non_string_names(self):
        for fact in (ifds.ZERO, 0):
            with self.subTest(fact=fact), self.assertRaisesRegex(ValueError, "ordinary facts"):
                ifds.Program({fact}, {"main": ("start", "done", {
                    "start": (("done", ifds.relation(generate=[fact])),), "done": ()})})

    def test_recursive_result_growth(self):
        exact, _ = graph.returns()
        for x, y, base in product(range(8), range(8), (True, False)):
            p = ifds.residues(x, y, base=base)
            result, paths, end, summaries = ifds.tabulate(p)
            self.assertEqual((result, paths, end, summaries), ifds.tabulate(p, lifo=True))
            expected = set()
            for name, z in (("a", x), ("b", y)):
                for i, j in exact:
                    if base and z == i:
                        expected.add(name+str(j))
            self.assertEqual(result["done"], expected)
            self.assertEqual((ifds.ZERO, "B", ifds.ZERO) in paths, base)
            if (x, y) == (0, 1):
                self.assertEqual(len(paths), 30 if base else 5)

    def test_distributivity(self):
        maps = values.branches()
        self.assertTrue(all(map(values.distributive, maps.values())))
        self.assertEqual([maps["whole"][i] for i in range(4)], ["?", 0, "?", 2])
        self.assertFalse(values.distributive(values.lift(lambda x: x % 2)))


class Specialization(unittest.TestCase):
    def test_versions(self):
        old, new = clone.versions()
        for x in (-2147483648, -3, 0, 7, 2147483645, 2147483646, 2147483647):
            self.assertEqual(run(old, "fixed", x), run(new, "fixed", x))
            for fee in (-1, 0, 1, 2, 3, 2147483647):
                self.assertEqual(run(old, "variable", x, fee), run(new, "variable", x, fee))
                _, result, events, _ = clone.select(new, x, fee, "guard")
                self.assertEqual((result, events), run(old, "price", x, fee)[:2])
        self.assertEqual(clone.select(new, 2147483646, 0, "assume")[1], "overflow")

    def test_resume(self):
        for n, i, alias in product(range(-2, 6), range(-2, 6), (True, False)):
            if alias and n != i:
                continue
            index = n+1 if alias else i
            result = ("value", 10*(index+1)+n) if 0 <= index < 3 else ("bounds",)
            mem = (n+1,) if alias else (n+1, i)
            for policy in ("generic", "early", "late"):
                self.assertEqual(resume.dispatch(n, i, policy, aliased=alias)[0], (result, mem, (n,)))

    def test_late_failure(self):
        self.assertEqual(resume.dispatch(4, 3, "restart")[0], (("bounds",), (6, 3), (4, 5)))
        self.assertEqual(resume.dispatch(4, 1, "forget")[0], (("value", 25), (5, 1), (4,)))


if __name__ == "__main__":
    unittest.main()
