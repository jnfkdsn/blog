from itertools import permutations
import unittest

from cfg import Graph, LIMIT, load, collect
from equations import Reaching, Live, Constants, System, rounds, worklist, path_outputs


class Executions(unittest.TestCase):
    def test_history_projection(self):
        g = load("origin")
        snapshots = []
        for b, label in [(True, "L.0"), (False, "R.0")]:
            reached = collect(g, [[b]])
            at = [s for s in reached if s[:2] == ("J", 1)]
            self.assertEqual(len(at), 1)
            self.assertEqual(dict(at[0][3])["x"], label)
            snapshots.append(at[0][:3])
            self.assertEqual({s[:3] for s in reached},
                             {s[:3] for s in collect(g, [[b]], False)})
        self.assertEqual(*snapshots)

    def test_count_independent_witnesses(self):
        g = load("count")
        for start in range(-4, 16):
            states = collect(g, [[start]])
            self.assertEqual({(dict(env)["n"], dict(tags)["n"])
                              for p, i, env, tags in states if (p, i) == ("H", 0)},
                             {(start, "arg")} | {(n, "B.0") for n in range(start)})
            self.assertEqual([s[1] for s in states if s[0] is None],
                             [("return", min(0, start))])
        self.assertEqual(collect(g, []), set())
        with self.assertRaises(RuntimeError):
            collect(g, [[20]], budget=8)

    def test_overflow_has_no_write(self):
        g = load("overflow")
        terminal, = [s for s in collect(g, [[LIMIT-1]]) if s[0] is None]
        self.assertEqual(terminal[1], ("overflow", "E.0"))
        self.assertEqual(dict(terminal[2])["x"], LIMIT-1)
        self.assertEqual(dict(terminal[3])["x"], "arg")
        for x in (True, LIMIT, -LIMIT-1):
            with self.assertRaises(ValueError):
                g.initial([x])

    def test_argument_iterator_and_history_mode(self):
        g = load("count")
        self.assertEqual(collect(g, [iter([1])]), collect(g, [[1]]))
        g = load("overflow")
        s = g.step(g.initial(iter([0])), history=False)
        self.assertEqual(dict(s[2]), {"x": 1})
        self.assertEqual(s[3], ())
        with self.assertRaisesRegex(ValueError, "missing history"):
            g.step(s)
        self.assertEqual(g.step(s, history=False)[3], ())

    def test_structural_input(self):
        with self.assertRaisesRegex(ValueError, "undefined read"):
            Graph({"entry": "E", "params": [["b", "bool"]], "blocks": {
                "E": [["br", "b", "L", "R"]], "L": [["set", "x", 1], ["jump", "J"]],
                "R": [["jump", "J"]], "J": [["ret", "x"]]}})

    def test_cycle_without_return(self):
        g = load("spin")
        self.assertEqual(g.dead, {"D"})
        self.assertEqual({s[:2] for s in collect(g, [[True, 2]])},
                         {("E", 0), ("H", 0), ("B", 0), ("B", 1)})
        self.assertEqual(worklist(System(g, Live())).values["H"], {"b", "x"})


class Equations(unittest.TestCase):
    def test_queue_orders(self):
        for case in ["origin", "sum", "repeat", "count", "spin", "overflow", "checked", "zero"]:
            g = load(case)
            for a in [Reaching(g), Live(), Constants(g)]:
                s = System(g, a)
                ref = rounds(s)
                for order in permutations(g.order) if case == "count" else [s.order, s.order[::-1]]:
                    q = worklist(s, order=order)
                    self.assertEqual(s.audit(q.values), {})
                    self.assertEqual(q.values, ref.values)
                    self.assertEqual(q.enqueued, q.evaluations)

    def test_normal_successor_filters_histories(self):
        g = load("checked")
        states = collect(g, [[False], [True]])
        for number, origins in [(0, {"L.0", "R.0"}), (1, {"L.0"})]:
            self.assertEqual({dict(tags)["y"] for p, i, _, tags in states
                              if (p, i) == ("J", number)}, origins)
        out = worklist(System(g, Reaching(g))).values["J"]
        self.assertEqual({loc for v, loc in out if v == "y"}, {"L.0", "R.0"})

    def test_read_before_overwrite(self):
        g = Graph({"entry": "E", "params": [["x", "i32"]],
                   "blocks": {"E": [["add", "x", "x", 1], ["ret", 0]]}})
        self.assertEqual(worklist(System(g, Live())).values["E"], {"x"})

    def test_weak_transfer(self):
        g = load("zero")
        a = Constants(g)
        self.assertEqual(worklist(System(g, a)).values["E"]["z"], "?")
        self.assertEqual([v["z"] for _, v in path_outputs(g, a, "E")], ["?"])
        for x in [-LIMIT, -1, 0, 1, LIMIT-1]:
            self.assertEqual([s[1] for s in collect(g, [[x]]) if s[0] is None],
                             [("return", 0)])

    def test_missing_notification(self):
        g = load("count")
        s = System(g, Reaching(g))
        self.assertEqual(worklist(s).values["R"],
                         {("n", "arg"), ("c", "H.0"), ("n", "B.0")})
        missed = worklist(s, omit=("B", "H"))
        bad = s.audit(missed.values)
        self.assertEqual(list(bad), ["H"])
        self.assertEqual(bad["H"][1] - bad["H"][0], {("n", "B.0")})

    def test_schedules_mask_missing_notification(self):
        g = load("count")
        s = System(g, Reaching(g))
        reference = rounds(s).values
        failed = set()
        for order in permutations(s.order):
            r = worklist(s, omit=("B", "H"), order=order)
            self.assertEqual(set(s.audit(r.values)), set() if r.values == reference else {"H"})
            if r.values != reference:
                failed.add("".join(order))
        self.assertEqual(failed, {"EHBR", "EHRB", "ERHB", "REHB"})

    def test_correlation(self):
        g = load("sum")
        a = Constants(g)
        items = list(path_outputs(g, a, "J"))
        self.assertEqual([(v["x"], v["y"], v["z"]) for _, v in items],
                         [(1, 2, 3), (2, 1, 3)])
        self.assertEqual(a.join(item for _, item in items)["z"], 3)
        self.assertEqual(worklist(System(g, a)).values["J"]["z"], "?")
        self.assertIsNone(a.transfer("J", g.blocks["J"], a.bottom))

    def test_infeasible(self):
        g = load("repeat")
        states = collect(g, [[True], [False]])
        a = Reaching(g)
        for p, only in [("T", "L.0"), ("F", "R.0")]:
            concrete = {dict(t)["x"] for q, _, _, t in states if q == p}
            self.assertEqual(concrete, {only})
            all_paths = a.join(v for _, v in path_outputs(g, a, p))
            self.assertEqual(all_paths, worklist(System(g, a)).values[p])
            self.assertEqual({d for v, d in all_paths if v == "x"}, {"L.0", "R.0"})

    def test_reject_cycle_in_path_enumerator(self):
        g = load("count")
        with self.assertRaises(ValueError):
            list(path_outputs(g, Reaching(g), "H"))


if __name__ == "__main__":
    unittest.main()
