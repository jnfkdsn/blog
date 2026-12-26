"""Reverse discovery and forward propagation on one fixed graph snapshot."""
from collections import ChainMap, deque
from dataclasses import dataclass
from writers import Work, full, loop, names, stabilize


@dataclass(frozen=True)
class Reply:
    facts: frozenset
    complete: bool
    opened: tuple


class Session:
    def __init__(self, graph, *, graph_order=False):
        self._graph = graph
        self._graph_order = graph_order
        self.order_scans = 0
        self._answers = {}
        self.work = Work()

    def ask(self, target, budget=None, log=None):
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ValueError("nonnegative row budget required")
        g, w = self._graph, self.work
        if target not in g.rows:
            raise KeyError(target)
        if target in self._answers:
            return Reply(self._answers[target], True, ())
        opened = {}
        todo = deque([target])
        while todo:
            u = todo.popleft()
            if u in opened or u in self._answers:
                continue
            if budget is not None and len(opened) == budget:
                return Reply(g.upper, False, tuple(opened))
            opened[u] = None
            w.expanded += 1
            deps = g.rows[u].deps
            w.follows += len(deps)
            todo.extend(deps)
        # Only closed requests may write the cache. A budget miss above
        # returns before any transient bottom or partial fact is installed.
        queue = opened
        if self._graph_order:
            self.order_scans += len(g.rows)
            queue = [v for v in g.rows if v in opened]
        # Only stable rows may outlive this query. A cancelled propagation
        # discards its temporary rows, leaving older complete results usable.
        pending = {}
        stabilize(g, ChainMap(pending, self._answers), queue, w, log)
        self._answers.update(pending)
        return Reply(self._answers[target], True, tuple(opened))


def remember_too_early(g, target):
    """Deliberately wrong on cycles: a visited row doubles as a final answer."""
    memo = {}

    def visit(u):
        if u not in memo:
            row = g.rows[u]
            memo[u] = frozenset()
            memo[u] = row.gen.union(*(visit(v) for v in row.deps))
        return memo[u]
    visit(target)
    return memo


def report():
    for mode in ("pass", "may", "store"):
        g = loop(mode)
        s, log = Session(g), []
        q = s.ask("Q", log=log)
        print(mode, "opened", *q.opened, "answer", names(q.facts))
        print("  after K", names(s.ask("K").facts), "H reads", len(g.rows["H"].deps))
        if mode == "may":
            for node, before, after in log:
                print(" ", node, before, "->", after)
            print("early L", names(remember_too_early(g, "Q")["L"]),
                  "stable L", names(s.ask("L", 0).facts))
    print("small index", loop().size(), "full", full(loop())[1])
    g = loop(extra=16)
    print("index size", g.size())
    for graph in (loop(), g):
        control = Session(graph, graph_order=True)
        expected, total = full(graph)
        assert control.ask("Q").facts == expected["Q"]
        print("Q graph order", len(graph.rows), "filter reads", control.order_scans,
              "full/demand", total.evaluations, control.work.evaluations, control.work)
    for requests in (["Q"], ["Q", "L", "K", "Q"], list(g.rows)):
        s = Session(g)
        expect, w = full(g)
        for u in requests:
            assert s.ask(u).facts == expect[u]
        print("requests", len(requests), "demand", s.work)
    print("full", w)
    s = Session(g)
    for limit in (5, 6, 0):
        reply = s.ask("Q", limit)
        print("budget", limit, "complete", reply.complete, names(reply.facts), "opened", *reply.opened)


if __name__ == "__main__":
    report()
