import unittest
from itertools import product

from measure import orders
from demand import Session, remember_too_early
from monotone import brittle, covers
from observed import execute, program, redirect
from rules import Bits, Rule, combined, grammar
from support import mul_rules
from search import cases, certify, count, failure, score, sound, stages, union
from update import by_component, edits, regional, split_cycle
from writers import Graph, Step, check, full, loop


def reachable_writers(steps):
    """Explore (program point, last writer), without using any equation or index."""
    visited = {node: set() for node in steps}
    pending = [("E", "E")]
    while pending:
        node, writer = pending.pop()
        if writer in visited[node]:
            continue
        visited[node].add(writer)
        for dest, step in steps.items():
            if node not in step.pred:
                continue
            if step.effect in ("pass", "may"):
                pending.append((dest, writer))
            if step.effect in ("store", "may"):
                pending.append((dest, dest))
    return visited


class Demand(unittest.TestCase):
    def test_actual_calls(self):
        fs, m = program()
        other = redirect(fs,m)
        for same, flag, n in product((True, False), (-1,1), (-1,0,1,3)):
            first = 1 if flag < 0 else 2
            self.assertEqual(execute(m,same,flag,n)[:2], (3 if same and n>0 else first, []))
            self.assertEqual(execute(other,same,flag,n)[:2], (first, []))

    def test_discovery_is_not_completion(self):
        g = loop()
        self.assertEqual(remember_too_early(g, "Q")["L"], {"K"})
        s = Session(g)
        self.assertEqual(s.ask("Q").facts, {"A","B","K"})
        self.assertEqual(s.ask("L",0).facts, {"A","B","K"})
        self.assertTrue(s.ask("L",0).complete)

    def test_budget(self):
        s = Session(loop(extra=16))
        result = s.ask("Q",5)
        self.assertFalse(result.complete)
        self.assertEqual(result.facts, {"A","B","K","E","U0"})
        self.assertFalse(s.ask("A",0).complete)
        self.assertEqual(len(s.ask("Q",6).opened),6)
        self.assertEqual(s.ask("Q",0).facts, {"A","B","K"})
        with self.assertRaises(ValueError):
            s.ask("Q",-1)

    def test_orders(self):
        for op in ("pass", "may", "store"):
            g = loop(op,extra=3)
            expected, _ = full(g)
            for todo in (g.rows, reversed(g.rows)):
                s = Session(g)
                for q in todo:
                    self.assertEqual(s.ask(q).facts, expected[q])

    def test_cancelled_propagation(self):
        class Interrupt:
            def __init__(self):
                self.seen = 0

            def append(self, record):
                self.seen += 1
                if self.seen == 11:
                    raise KeyboardInterrupt

        session = Session(loop())
        session.ask("E")
        with self.assertRaises(KeyboardInterrupt):
            session.ask("Q", log=Interrupt())
        self.assertTrue(session.ask("E", 0).complete)
        self.assertFalse(session.ask("Q", 0).complete)
        self.assertFalse(session.ask("L", 0).complete)
        self.assertEqual(session.ask("Q").facts, {"A", "B", "K"})
        self.assertEqual(session.ask("L", 0).facts, {"A", "B", "K"})

    def test_graph_order(self):
        for extra in (0, 16):
            g = loop(extra=extra)
            s = Session(g, graph_order=True)
            self.assertFalse(s.ask("Q", 5).complete)
            self.assertEqual(s.order_scans, 0)
            self.assertEqual(s.ask("Q").facts, full(g)[0]["Q"])
            self.assertEqual(s.work.evaluations, 9)
            self.assertTrue(s.ask("L", 0).complete)
            self.assertEqual(s.order_scans, len(g.rows))

    def test_graph_invariants(self):
        with self.assertRaises(ValueError):
            Graph({"E":Step((),"entry"), "X":Step(("X",),"store")})
        with self.assertRaises(ValueError):
            Graph({"E":Step((),"entry"), "X":Step(("other",))})


class Updates(unittest.TestCase):
    def test_ghost(self):
        old, cut = loop("pass"), loop("pass", take_b=False)
        self.assertTrue(check(cut, full(old)[0]))
        self.assertFalse(check(old, full(cut)[0]))
        self.assertEqual(full(cut)[0]["Q"], {"A"})

    def test_all_writers_have_witnesses(self):
        for label, graph in edits():
            with self.subTest(snapshot=label):
                self.assertEqual(full(graph)[0], reachable_writers(graph.steps))

    def test_repair(self):
        items = list(edits())
        for (_,g), (_,h) in product(items, repeat=2):
            before, _ = full(g)
            expected, _ = full(h)
            for method in (regional, by_component):
                self.assertEqual(method(g,h,before)[0],expected)

    def test_reuse_part_of_a_former_cycle(self):
        g, h = split_cycle()
        before, _ = full(g)
        after, cost = by_component(g,h,before)
        self.assertEqual(after, reachable_writers(h.steps))
        self.assertEqual(after, before)
        self.assertEqual(cost.cleared, ["H"])

    def test_stable_boundary(self):
        gs = dict(edits())
        old, new = gs["original"],gs["insert pass X"]
        for method, updated in ((regional,True),(by_component,False)):
            _, cost = method(old,new,full(old)[0])
            self.assertEqual("Q" in cost.cleared, updated)


class Timing(unittest.TestCase):
    def test_balanced_schedule(self):
        methods = ("ends", "guards", "products", "both-orders")
        rows = list(orders(methods))
        self.assertEqual(len(rows),12)
        for i in range(4):
            self.assertCountEqual([row[i] for row in rows],methods*3)
        for x,y in product(methods, repeat=2):
            if x==y:
                continue
            self.assertEqual(sum(row.index(x)<row.index(y) for row in rows),6)
            self.assertEqual(sum(row.index(x)+1==row.index(y) for row in rows),3)


class Transformers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(cases())
        cls.bank = certify(cls.data, grammar())
        cls.plans = list(stages(cls.bank))

    def test_oracle(self):
        self.assertEqual(len(self.data),6561)
        self.assertEqual(score(self.data, lambda a,b: mul_rules(a,b)[2]),(5562,2973))
        self.assertEqual([goal for a,b,goal in self.data if a == b == Bits(0,5)], [Bits(4,1)])

    def test_refutations(self):
        self.assertEqual(len(self.bank.hits),107)
        self.assertEqual(len(self.bank.rejected),168)
        for r,i in self.bank.rejected.items():
            failure(self.data,r,i)

    def test_coverage(self):
        targets = [(9020,5120),(9406,5414),(10334,6262)]
        for (_,hits,chosen,steps), target in zip(self.plans,targets):
            self.assertEqual(score(self.data,lambda a,b:combined(chosen,a,b)),target)
            total = union(hits,hits)
            self.assertEqual(steps[-1][-1],count(total))
            self.assertEqual(union(hits,chosen),total)
            for rule in chosen:
                self.assertNotEqual(union(hits,[r for r in chosen if r != rule]),total)

    def test_monotonicity(self):
        for _,_,chosen,_ in self.plans:
            table = {(a,b):combined(chosen,a,b) for a,b,_ in self.data}
            self.assertEqual(covers(self.data,table),(34992,None))
        self.assertTrue(all(sound(brittle(a,b),goal) for a,b,goal in self.data))
        self.assertIsNotNone(covers(self.data,{(a,b):brittle(a,b) for a,b,_ in self.data})[1])

    def test_width(self):
        with self.assertRaises(ValueError):
            Rule("interval")(Bits(0,0,5),Bits(0,0))


if __name__ == "__main__":
    unittest.main()
