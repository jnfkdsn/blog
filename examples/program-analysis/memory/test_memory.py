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
import order_study as study
import flow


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

    def test_unconditional_reference(self):
        # The last program stops but the later assignment supplies its read.
        for code in (SAMPLES["fork"], SAMPLES["late"], SAMPLES["self"],
                     [("new", "p", "@S"), ("write", "p", "p"), ("read", "q", "p")],
                     [("&", "p", "a"), ("read", "x", "p"), ("&", "a", "b")]):
            self.assertTrue(study.supplied(code))
            study.check(code, permutations(code))
        # Same assignment to x, but b never reaches the read's source.
        bad = [("&", "p", "a"), ("read", "x", "p"), ("&", "x", "b")]
        self.assertFalse(study.supplied(bad))
        self.assertNotEqual(study.observed(Classes(bad)), study.closure(bad))
        self.assertEqual(study.observed(Classes(reversed(bad))), study.closure(bad))
        # An empty source can also leave the same partition in all orders.
        empty = [("=", "x", "y"), ("=", "y", "x")]
        self.assertFalse(study.supplied(empty))
        self.assertNotEqual(study.observed(Classes(empty)), study.closure(empty))
        self.assertEqual(study.observed(Classes(empty)), study.observed(Classes(reversed(empty))))

    def test_parent_and_child(self):
        code = [("&", "p", "a"), ("&", "q", "a"), ("&", "r", "b"),
                ("&", "s", "b"), ("=", "p", "r"), ("&", "a", "a")]
        g = Classes(code)
        s = g.objects["s"]
        ts, tr, tp, ta = (g.label.index("T(" + x + ")") for x in "srpa")
        self.assertEqual((g.child[s], g.parent[ts], g.parent[tr]), (ts, tr, tp))
        self.assertEqual(g.target("s"), tp)
        self.assertEqual((g.child[s], g.parent[ts], g.child[tp]), (ts, tp, ta))
        self.assertEqual(g.find(ta), tp)
        self.assertEqual(g.expand()["s"], {"a", "b"})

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


class Pointwise(unittest.TestCase):
    def test_loop(self):
        for bypass, peel in product((False, True), repeat=2):
            g = flow.example(bypass=bypass, peel=peel)
            trace = []
            incoming, result = flow.solve(g, trace)
            exact = flow.explore(g)
            self.assertEqual({m["x"] for m in exact["Z"]},
                             {"mark", "seed"} if bypass else {"mark"})
            self.assertEqual(result["Z"]["x"],
                             {"mark"} if peel and not bypass else {"mark", "seed"})
            self.assertEqual(scan(flow.straight(g))[0]["x"], {"old", "seed", "mark"})
            for block, states in exact.items():
                for state in states:
                    for cell, target in state.items():
                        if target is not None:
                            self.assertIn(target, result[block][cell])
            if not bypass and not peel:
                self.assertEqual([s["p"] for b, s, _ in trace if b == "H"],
                                 [{"a"}, {"a", "b"}, {"a", "b"}])
                self.assertEqual(incoming["H"]["a"], {"seed", "mark"})

    def test_weak_then_read(self):
        # A genuine diamond: each arm writes a different address through p.
        g = {"A": ((("&", "v", "new_value"), ("&", "a", "old"), ("&", "b", "old")), ("L", "R")),
             "L": ((("&", "p", "a"),), ("J",)),
             "R": ((("&", "p", "b"),), ("J",)),
             "J": ((("write", "p", "v"), ("read", "x", "p")), ())}
        self.assertEqual(flow.solve(g)[1]["J"]["x"], {"new_value", "old"})
        self.assertEqual({m["x"] for m in flow.explore(g)["J"]}, {"new_value"})
        g["A"] = g["A"][0], ("L",)
        self.assertEqual(flow.solve(g)[1]["J"]["x"], {"new_value"})

    def test_stop_and_later_reach(self):
        # Impossible at first, then one incoming path initializes a.
        g = {"A": ((("&", "p", "a"),), ("J", "B")),
             "B": ((("&", "a", "v"),), ("J",)),
             "J": ((("read", "x", "p"),), ())}
        trace = []
        self.assertEqual(flow.solve(g, trace)[1]["J"]["x"], {"v"})
        self.assertIsNone(trace[1][2])
        g["A"] = g["A"][0], ("J",)
        self.assertIsNone(flow.solve(g)[1]["J"])
        with self.assertRaises(ValueError):
            flow.solve({"A": ((("new", "p", "@S"),), ())})

    def test_iterator_blocks_and_arcs(self):
        line = {"A": ((("&", "a", "b"),), ("Z",)), "Z": ((("=", "x", "a"),), ())}
        for graph in (line, flow.example(), flow.example(bypass=True)):
            for block, arcs in product((tuple, iter), repeat=2):
                for run in (flow.solve, flow.explore):
                    given = {b: (block(code), arcs(succ)) for b, (code, succ) in graph.items()}
                    self.assertEqual(run(given), run(graph))
        self.assertEqual(flow.solve(line)[1]["Z"]["x"], {"b"})

    def test_join_can_invent_a_surviving_path(self):
        g = {"A": ((), ("L", "R")),
             "L": ((("&", "p", "a"),), ("J",)),
             "R": ((("&", "v", "mark"),), ("J",)),
             "J": ((("write", "p", "v"), ("=", "x", "a")), ())}
        self.assertEqual(flow.explore(g)["J"], [])
        self.assertEqual(flow.solve(g)[1]["J"]["x"], {"mark"})

    def test_transfer_monotone(self):
        # All comparable pairs of two-row states, including uninitialized cells.
        sets = [frozenset(), frozenset("a"), frozenset("b"), frozenset("ab")]
        states = [dict(zip("ab", rows)) for rows in product(sets, repeat=2)]
        for left, right in product(states, repeat=2):
            if flow.join(left, right) != right:
                continue
            for stmt in product(("&", "=", "read", "write"), "ab", "ab"):
                a, b = flow.step(left, stmt), flow.step(right, stmt)
                self.assertEqual(flow.join(a, b), b, (left, right, stmt))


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
