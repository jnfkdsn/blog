"""Two exact update strategies for the finite equations in writers.py.

old_values must be the complete least solution for the old snapshot.
Incomplete or budget-limited answers are never passed in as old solutions.
"""
from collections import deque
from dataclasses import dataclass, field
from support import components
from writers import Graph, Step, Work, full, loop, stabilize, names, check


@dataclass
class Maintenance:
    work: Work = field(default_factory=Work)
    rows_compared: int = 0
    users_scanned: int = 0          # closure only, both versions
    decomposition: tuple = ()       # new dependency graph size (V,D)
    boundary_checks: int = 0        # external dependency entries checked
    cleared: list = field(default_factory=list)


def seeds(old, new, cost):
    keys = old.rows.keys() | new.rows.keys()
    cost.rows_compared = len(keys)
    return {n for n in keys if old.rows.get(n) != new.rows.get(n)}


def affected(old, new, changed, cost):
    """Close in the union, including users of deleted definitions."""
    todo = list(changed)
    seen = set(todo)
    while todo:
        u = todo.pop()
        for g in (old, new):
            for v in g.users.get(u, ()):
                cost.users_scanned += 1
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
    return [n for n in new.rows if n in seen]


def regional(old, new, old_values):
    cost = Maintenance()
    values = {v: old_values[v] for v in new.rows if v in old.rows}
    region = affected(old, new, seeds(old, new, cost), cost)
    cost.cleared.extend(region)
    stabilize(new, values, region, cost.work)
    return values, cost


def groups(g):
    """Topological order of the current dependency SCCs, including singletons."""
    label = components(g.rows, g.edges)
    members = {}
    for n in g.rows:
        members.setdefault(label[n], []).append(n)
    incoming = {s: 0 for s in members}
    after = {s: [] for s in members}
    for u, v in g.edges:
        if label[u] != label[v]:
            after[label[u]].append(label[v])
            incoming[label[v]] += 1
    todo = deque(s for s, count in incoming.items() if not count)
    while todo:
        s = todo.popleft()
        yield members[s]
        for t in after[s]:
            incoming[t] -= 1
            if not incoming[t]:
                todo.append(t)


def by_component(old, new, old_values):
    cost = Maintenance(decomposition=(len(new.rows), len(new.edges)))
    changed = seeds(old, new, cost)
    values = {v: old_values[v] for v in new.rows if v in old.rows}
    for group in groups(new):
        inside = set(group)
        redo = bool(inside & changed)
        for v in group:
            for u in new.rows[v].deps:
                if u not in inside:
                    cost.boundary_checks += 1
                    if values[u] != old_values.get(u):
                        redo = True
        if redo:
            cost.cleared.extend(group)
            stabilize(new, values, group, cost.work)
    return values, cost


def edits():
    # Each pair gives a complete new snapshot, not just the changed rows.
    g = loop("pass")
    yield "original", g
    yield "remove B-H", loop("pass", take_b=False)
    yield "restore B-H", g
    h = loop("store")
    yield "call put, same cell", h
    yield "redirect to skip", g
    yield "insert pass X", Graph({**g.steps, "X": Step(("A",)), "H": Step(("X","B","L"))})
    yield "remove X", g
    yield "may write", loop("may")
    k = Graph({**g.steps, "K": Step(("H",), "may"), "L": Step(("K",), "store")})
    yield "overwrite L", k
    yield "insert D", Graph({**k.steps, "D": Step(("H",), "may"), "Q": Step(("D",))})
    yield "delete D", k


def split_cycle():
    """An independent edit. L becomes another exit; the result at H is unchanged."""
    old = loop("pass")
    new = Graph({**old.steps, "H": Step(("A", "B"))})
    return old, new


def report():
    items = list(edits())
    old = items[0][1]
    expected, _ = full(old)
    kept_region, kept_scc = expected, expected
    for what, new in items[1:]:
        if what == "remove B-H":
            print("stale", names(expected["Q"]), "equations hold", check(new, expected))
        if what == "restore B-H":
            print("stale", names(expected["Q"]), "equations hold", check(new, expected))
        expected, w = full(new)
        kept_region, r = regional(old, new, kept_region)
        kept_scc, c = by_component(old, new, kept_scc)
        assert expected == kept_region == kept_scc
        print(what, "K", names(expected["K"]), "L", names(expected["L"]),
              "Q", names(expected["Q"]), "cycles", [s for s in groups(new) if len(s)>1])
        print("  graphs", old.size(), new.size(), "rows compared", c.rows_compared)
        print("  evaluations full/region/scc", w.evaluations, r.work.evaluations,
              c.work.evaluations, "region", r.cleared, "scc", c.cleared)
        print("  closure edges", r.users_scanned, "SCC input", c.decomposition,
              "SCC external reads", c.boundary_checks)
        old = new

    old, new = split_cycle()
    before, _ = full(old)
    expected, w = full(new)
    region, r = regional(old, new, before)
    components_result, c = by_component(old, new, before)
    assert before == expected == region == components_result
    print("separate case: remove L-H, H", names(expected["H"]))
    print("  evaluations full/region/scc", w.evaluations, r.work.evaluations, c.work.evaluations,
          "region", r.cleared, "scc", c.cleared)


if __name__ == "__main__":
    report()
