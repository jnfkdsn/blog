"""One stable, initialized cell. All control nodes are reachable from E.

Facts are names of last writers, not stored values. A 'may' step can either
write this cell or leave it alone. Choices are independent in this model.
"""
from collections import deque
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Step:
    pred: tuple
    effect: str = "pass"

    def __post_init__(self):
        object.__setattr__(self, "pred", tuple(self.pred))
        if self.effect not in ("entry", "store", "may", "pass"):
            raise ValueError("unknown effect")


@dataclass(frozen=True)
class Row:
    gen: frozenset
    deps: tuple


def successors(nodes, edges):
    table = {u: [] for u in nodes}
    for u, v in edges:
        table[u].append(v)
    return MappingProxyType({n: tuple(a) for n, a in table.items()})


class Graph:
    """Build fresh indexes from the supplied control graph. No in-place edits."""
    def __init__(self, steps):
        self.steps = steps = MappingProxyType(dict(steps))
        if steps.get("E") != Step((), "entry"):
            raise ValueError("E is the entry")
        for v, op in steps.items():
            if not isinstance(v, str) or not v or (op.effect == "entry") != (v == "E"):
                raise ValueError("node identity or entry mismatch")
            if len(set(op.pred)) != len(op.pred) or any(u not in steps for u in op.pred):
                raise ValueError("duplicate or unknown predecessor")
        self.control = successors(steps, ((u,v) for v,s in steps.items() for u in s.pred))
        seen, todo = set(), ["E"]
        while todo:
            u = todo.pop()
            if u not in seen:
                seen.add(u)
                todo.extend(self.control[u])
        if len(seen) != len(steps):
            raise ValueError("remove unreachable instructions first")
        self.rows = MappingProxyType({
            v: Row(frozenset() if s.effect == "pass" else frozenset([v]),
                   s.pred if s.effect in ("pass", "may") else ())
            for v, s in steps.items()
        })
        self.edges = tuple((u,v) for v,r in self.rows.items() for u in r.deps)
        self.users = successors(steps, self.edges)
        self.upper = frozenset(n for n, r in self.rows.items() if r.gen)

    def size(self):
        """Input sizes for construction: nodes, control edges, dependency edges."""
        return len(self.rows), sum(map(len, self.control.values())), len(self.edges)


@dataclass
class Work:
    expanded: int = 0       # rows first opened in a backward search
    follows: int = 0        # dependency entries traversed backward (including cache hits)
    evaluations: int = 0    # applications of row equations
    inputs: int = 0         # dependency entries read by those evaluations
    notices: int = 0        # forward subscriber entries visited, even outside a slice
    gains: int = 0          # facts inserted, counting repeated nodes across runs


def evaluate(row, values):
    return row.gen.union(*(values[u] for u in row.deps))


def stabilize(g, values, region, work, log=None):
    """From bottom inside region. Outside dependencies must already be final.

    The order of region is the initial FIFO order. Restrict notifications
    even when there are users outside region which have not been computed.
    """
    queue = deque(region)
    active = set(queue)
    pending = active.copy()
    for u in active:
        values[u] = frozenset()
    while queue:
        u = queue.popleft()
        pending.remove(u)
        row = g.rows[u]
        work.evaluations += 1
        work.inputs += len(row.deps)
        now = evaluate(row, values)
        if log is not None:
            log.append((u, names(values[u]), names(now)))
        if now == values[u]:
            continue
        work.gains += len(now) - len(values[u])
        values[u] = now
        for v in g.users[u]:
            work.notices += 1
            if v in active and v not in pending:
                queue.append(v)
                pending.add(v)


def full(g):
    values, work = {}, Work()
    stabilize(g, values, g.rows, work)
    return values, work


def check(g, values):
    return set(g.rows) == set(values) and all(
        evaluate(row, values) == values[u] for u, row in g.rows.items())


def names(items):
    return "{" + ",".join(sorted(items)) + "}"


def loop(effect="may", *, take_b=True, extra=0):
    # A and B write different values to the same cell. Fork to U is optional.
    steps = {"E": Step((), "entry"), "A": Step(("E",), "store"),
             "B": Step(("E",), "store"),
             "H": Step(("A", "B", "L") if take_b else ("A", "L")),
             "K": Step(("H",), effect), "L": Step(("K",)), "Q": Step(("H",))}
    prev = "E"
    for i in range(extra):
        node = "U"+str(i)
        steps[node] = Step((prev,), "store" if i == 0 else "pass")
        prev = node
    return Graph(steps)
