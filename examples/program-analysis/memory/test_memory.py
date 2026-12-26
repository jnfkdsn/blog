from itertools import permutations, product
import unittest

from cells import SAMPLES, collect
from inclusion import scan, solve
from unify import Classes
from heap import Heap, snapshots, reachable
from lab import census, from_targets, reordered
from regions import Span, classify, exact, killed, modref, alternatives
from versions import Op, Flow, X, Y, store, read, diamond, repeat, overwrite
import gather


class Pointers(unittest.TestCase):
    def test_enumerate(self):
        self.assertEqual(census(), dict(programs=6400, queries=38400, observed=5488,
                                        inclusion=7000, classes=13480))

    def test_static_reordering(self):
        for name, code in SAMPLES.items():
            seen, _ = collect(code)
            target = scan(code)[0]
            for order in (code, code[::-1], code[1:]+code[:1]):
                for collapse in (False, True):
                    self.assertEqual(solve(order, collapse=collapse)[0], target, name)
                sup = Classes(order).expand()
                self.assertTrue(all(seen[x] <= target[x] <= sup[x] for x in seen), name)

    def test_iterator_inputs(self):
        for code in SAMPLES.values():
            self.assertEqual(collect(code), collect(iter(code)))
            self.assertEqual(Classes(code).expand(), Classes(iter(code)).expand())
            self.assertEqual(solve(reversed(code), collapse=True)[0], scan(iter(code))[0])
            self.assertEqual(solve(reversed(code))[0], solve(code)[0])

    def test_constraint_order(self):
        code = [("&", "p", "a"), ("read", "x", "p"), ("&", "x", "b")]
        self.assertEqual(Classes(code).expand()["a"], set())
        self.assertEqual(Classes(reversed(code)).expand()["a"], {"b"})
        self.assertEqual(reordered(), dict(hits=14704, changed=608, completed_among_changed=0))

    def test_replay(self):
        code = SAMPLES["late"]
        self.assertEqual(solve(code, replay=False)[0]["x"], set())
        self.assertEqual(solve(code)[0]["x"], {"b"})
        self.assertEqual(collect(code)[0]["x"], {"b"})

    def test_cycles(self):
        rows, work = solve(SAMPLES["cycle"], collapse=True)
        self.assertEqual((rows["s"], rows["t"]), ({"p"}, {"q"}))
        self.assertEqual(work["send"], 0)
        self.assertEqual(Classes(SAMPLES["self"]).expand()["x"], {"p"})

    def test_conditional(self):
        self.assertEqual(Classes(SAMPLES["empty"]).expand()["p"], set())
        self.assertEqual(Classes(SAMPLES["empty"], eager=True).expand()["p"], {"a"})
        for code in permutations(SAMPLES["pending"]):
            self.assertTrue(Classes(code).aliases("p", "r"))
        many = [("=", str(i), "p") for i in range(2500)] + [("&", "p", "a")]
        cl = Classes(many)
        self.assertEqual(cl.solve_cost["wake"], 2500)
        self.assertTrue(cl.aliases("1", "2499"))

    def test_shared(self):
        code = SAMPLES["fork"]
        self.assertFalse(solve(code)[0]["p"] & solve(code)[0]["q"])
        self.assertTrue(Classes(code).aliases("p", "q"))
        for order in permutations(SAMPLES["store"]):
            self.assertTrue({"b", "c"} <= Classes(order).expand()["x"])


class Regions(unittest.TestCase):
    def test_overlap(self):
        for i, n, j, m in product(range(5), range(1, 6), range(5), range(1, 6)):
            left = (Span("a", i, n),)
            right = (Span("a", j, m),)
            common = set(range(i, i+n)) & set(range(j, j+m))
            self.assertEqual(classify(left, right), "MustAlias" if i == j else
                             "PartialAlias" if common else "NoAlias")
            self.assertEqual(exact(left, right), i == j and n == m)
            self.assertEqual(killed(left[0], right), {x-i for x in common})
        self.assertEqual(killed(X, (Span("a", 0, 3), Span("a", 1, 3))), {1, 2})

    def test_alternatives(self):
        self.assertEqual(classify((X,), (X, Y)), "MayAlias")
        s = alternatives(["@S"], [0], 4)
        self.assertEqual(classify(s, s), "MayAlias")
        self.assertEqual(classify(s, alternatives(["@S"], [4, 8], 1)), "NoAlias")
        self.assertEqual(modref(None, None, (X,)), "ModRef")
        self.assertEqual(modref((), (Y,), (X,)), "NoModRef")
        with self.assertRaises(ValueError):
            Span("a", 0, 0)

    def test_iterable_effects(self):
        self.assertEqual(classify((X, Y), iter((Y,))), "MayAlias")
        q = iter([Y])
        self.assertEqual(classify(q, q), "MustAlias")
        self.assertEqual(modref([Y], [X], iter([X])), "Mod")
        self.assertEqual(killed(X, iter([])), set())
        op = Op("call", iter([Span("a", 1, 1)]))
        g = Flow({"A": store(X, 3), "C": op, "W": store(X, 4), "Z": Op("ret")},
                 {"A": "C", "C": "W", "W": "Z"})
        for _ in range(2):
            self.assertEqual(g.observer("A"), ("C", 1))
        g = diamond(Op("store", (), iter([Y, X]), 1))
        for lookup in (g.dense, g.clobbers):
            self.assertEqual(lookup("J", iter([X])), {"d:A", "d:W"})

    def test_heap(self):
        self.assertEqual(snapshots(False).get("q"), {"a", "b", "null"})
        h = snapshots(True)
        self.assertEqual((h.get("q"), h.get("p")), ({"a"}, {"b"}))
        h.env["both"] = {"S*", "S!"}
        h.put("both", {"x"})
        self.assertEqual(h.get("p"), {"b", "x"})
        self.assertEqual(h.get("q"), {"a", "x"})

    def test_aging_cycles(self):
        h = Heap(True)
        h.allocate("x", "A")
        h.allocate("y", "B")
        h.put("x", h.env["x"])
        h.put("y", h.env["x"])
        h.allocate("z", "A")
        self.assertEqual(h.get("x"), {"A*"})
        self.assertEqual(reachable(h.fields, {"B!"}), {"A*", "B!"})
        h.allocate("z", "A")
        self.assertEqual(h.get("y"), {"A*"})
        self.assertEqual(h.get("x"), {"A*", "null"})


class Versions(unittest.TestCase):
    def test_sparse(self):
        for effect in [store(Y, 9), store(X, 9), store(X, 7), store(Span("a", 2, 1), 1),
                       Op("call", None, None), Op("call", None, ()), read(Y)]:
            for g in [diamond(effect), repeat(effect), overwrite(), overwrite(False, True)]:
                for b in g.ops:
                    for area in [(X,), (Y,), None]:
                        self.assertEqual(g.clobbers(b, area), g.dense(b, area))

    def test_reject_invalid_prefix(self):
        for code in ([], SAMPLES["fork"]+[("=", "r", "u")],
                     [("&", "q", "x")], [("&", "q", "a"), ("&", "a", "b")]):
            with self.assertRaises(ValueError):
                from_targets(iter(code))

    def test_targets_to_forwarding(self):
        prefix = SAMPLES["fork"]
        inc = (["b"], ["d:A"], 7, [7, 7])
        self.assertEqual(from_targets(prefix[:-1]), {"sets": inc, "classes": inc})
        plans = from_targets(prefix)
        self.assertEqual(plans["sets"], inc)
        self.assertEqual(plans["classes"], (["a", "b"], ["d:A", "d:W"], None, [7, 7]))
        for plan in from_targets(prefix + [("&", "q", "a")]).values():
            self.assertEqual(plan[2:], (None, [7, 9]))

    def test_forward(self):
        for g, node, paths in [(diamond, "J", [[0], [1]]),
                               (repeat, "B", [[1]*n+[0] for n in range(6)])]:
            for effect, answer in [(store(X, 7), 7), (store(Y, 9), 7), (store(X, 9), None),
                                   (store(Span("a", 0, 2), 7), None)]:
                graph = g(effect)
                self.assertEqual(graph.forward(node), answer)
                if answer is not None:
                    for path in paths:
                        self.assertEqual(graph.execute(path), graph.execute(path, replace={node: answer}))
            self.assertEqual(g(Op("call", None, ())).forward(node), 7)
            self.assertIsNone(g(Op("call", (), None)).forward(node))

    def test_reuse(self):
        for cell in (X, Y):
            graph = Flow({"A": read(X), "B": read(X), "C": Op("branch"),
                          "W": store(cell, 1), "Z": Op("ret")},
                         {"A": "B", "B": "C", "C": "WZ", "W": "B"})
            self.assertEqual(graph.reuse("A", "B"), cell == Y)
            self.assertEqual(graph.execute([0, 1]) == graph.execute([0, 1], replace={"B": "A"}),
                             cell == Y)
            self.assertFalse(graph.reuse("B", "A"))

    def test_same_clobbers(self):
        g = Flow({"A": store(X, 7), "R": read(X), "C": Op("branch"),
                  "W": store(X, 9), "D": Op("branch"), "J": read(X), "Z": Op("ret")},
                 {"A": "R", "R": "C", "C": "JW", "W": "D", "D": "RJ", "J": "Z"})
        for b in ("R", "J"):
            self.assertEqual(g.clobbers(b, (X,)), {"d:A", "d:W"})
        self.assertIn("R", g.dom["J"])
        self.assertFalse(g.reuse("R", "J"))
        self.assertNotEqual(g.execute([1, 1]), g.execute([1, 1], replace={"J": "R"}))

    def test_dead(self):
        for upper, fail in product((True, False), repeat=2):
            g = overwrite(upper, fail)
            equivalent = all(g.execute([p]) == g.execute([p], skip="A") for p in (0, 1))
            self.assertEqual(g.observer("A") is None, equivalent)
            self.assertEqual(equivalent, upper and not fail)

    def test_unknown_observer(self):
        for fx, live in [(Op("call", None, None), True), (Op("call", (), None), False),
                         (Op("store", (), (X, Y)), False), (read(Y), False), (read(X), True)]:
            g = Flow({"A": store(X, 8), "F": fx, "B": store(X, 1), "Z": Op("ret")},
                     {"A": "F", "F": "B", "B": "Z"})
            self.assertEqual(bool(g.observer("A")), live)
        g = Flow({"A": store(X, 8), "F": Op("call", (), None), "Z": Op("ret")},
                 {"A": "F", "F": "Z"})
        self.assertEqual(g.observer("A"), ("Z", 0))


class Views(unittest.TestCase):
    def test_hundred(self):
        self.assertEqual(gather.check(), {"wrong row": 6, "missed bounds": 6})

    def test_loop(self):
        triple = gather.loop_versions()
        for mode, n in product(gather.MODES, range(-1, 7)):
            source, _ = gather.loop(triple, "source", n, mode)
            actual, count = gather.loop(triple, "guarded", n, mode)
            self.assertEqual(actual, source)
            self.assertEqual(count, max(n, 0) if mode == "same" else int(n > 0))

    def test_distinct_backings(self):
        x, y = (gather.View([3], 0, 1) for _ in range(2))
        self.assertTrue(gather.apart(x, y))
