"""Compare fixed points to finite reachability oracles on small CFGs."""
from itertools import combinations, product
import unittest
from toycc.analysis.dataflow import available, cfg, dominance, liveness, reaching
from experiments.ssa.ssa_demo import source
from toycc.ir.ssa_ir import Function
from toycc.transforms import sealed
from toycc.transforms.construct import construct


def small_graphs():
    # A separate entry, each block has zero, one or two distinct targets.
    nodes = "AHJK"
    choices = [cs for n in range(3) for cs in combinations("HJK", n)]
    for targets in product(choices, repeat=len(nodes)):
        edges = dict(zip(nodes, targets))
        graph = {}
        for b, ts in edges.items():
            inst = [("set", "x", 1)] if b in "AJ" else []
            if b == "K":
                inst.append(("set", "z", "x"))
            end = [("ret", 0), ("jump", *ts), ("br", "c", *ts)][len(ts)]
            graph[b] = inst + [end]
        yield graph, edges


def walk(edges, start, blocked=None):
    seen, todo = set(), [start]
    while todo:
        b = todo.pop()
        if b != blocked and b not in seen:
            seen.add(b)
            todo.extend(edges[b])
    return seen


class PathFacts(unittest.TestCase):
    def test_dom_and_frontier(self):
        for graph, edges in small_graphs():
            live = walk(edges, "A")
            dom, parent, df = dominance(graph)
            self.assertEqual(dom.keys(), live)
            for d in live:
                region = live - walk(edges, "A", d)
                self.assertEqual(region, {b for b in live if d in dom[b]}, edges)
                self.assertEqual(df[d], {j for p in region for j in edges[p]
                                         if j == d or j not in region}, edges)
                if d != "A":
                    self.assertEqual(dom[parent[d]], dom[d] - {d})

    def test_rd_and_live(self):
        for graph, edges in small_graphs():
            # Traverse (block, most recent site) pairs, not sets of sites.
            todo = [("A", None)]
            seen = set()
            while todo:
                b, site = todo.pop()
                if (b, site) in seen:
                    continue
                seen.add((b, site))
                if b in "AJ":
                    site = b
                todo.extend((j, site) for j in edges[b])
            inside = reaching(graph)[0]
            live = liveness(graph)[0]
            for b in walk(edges, "A"):
                self.assertEqual({d for v, d, i in inside[b] if v == "x"},
                                 {d for start, d in seen if start == b and d}, edges)
                self.assertEqual("x" in live[b], "K" in walk(edges, b, "J") and b != "A", edges)

    def test_origins_after_construction(self):
        """Treat branches as nondeterministic. Every read at K must use the last
        write on that path, even when both writes assign the same constant.
        The state space is finite: SSA names hold source-site labels A or J.
        """
        for graph, edges in small_graphs():
            fn = Function(graph, {"c": "bool"}, "i32")
            for ir in (construct(fn), sealed.construct(fn),
                       sealed.construct(fn, reversed(cfg(graph)[0]))):
                seen = set()
                todo = [("A", None, None, {"c": "param"})]
                while todo:
                    b, p, last, env = todo.pop()
                    key = (b, p, last, tuple(sorted(env.items())))
                    if key in seen:
                        continue
                    seen.add(key)
                    env = {**env, **{v: env[args[p]] for v, args in ir.phis[b].items()}}
                    if b in "AJ":
                        last = b
                        env[ir.graph[b][0][1]] = b
                    if b == "K":
                        _, dest, arg = ir.graph[b][0]
                        self.assertEqual(env[arg], last, (edges, p, ir))
                        env[dest] = env[arg]
                    todo.extend((s, b, last, env) for s in edges[b])

    def test_available(self):
        e = ("add", "x", 1)
        graph = {"A": [("add", "q", "x", 1), ("jump", "H")],
                 "H": [("br", "c", "H", "X")], "X": [("ret", 0)]}
        self.assertEqual(available(graph)[0]["H"], {e})
        graph["H"].insert(0, ("add", "x", "x", 1))
        inside, out = available(graph)
        self.assertEqual((inside["H"], out["H"]), (set(), set()))

    def test_live_edges(self):
        ir = construct(source("mark"))
        inside, out, edges = liveness(ir.graph, ir.phis)
        self.assertEqual(inside["B3"], {"v0"})
        self.assertEqual(edges["B1", "B3"], {"v0", "v4.1"})
        self.assertEqual(edges["B4", "B3"], {"v0", "v4.4"})
        self.assertEqual(out["B1"], {"v0", "v1", "v2", "v3.1", "v4.1"})

    def test_reject_ambiguous_edges(self):
        for term in [("jump", "A"), ("br", "c", "H", "H")]:
            with self.assertRaises(ValueError):
                cfg({"A": [term], "H": [("ret", 0)]})
