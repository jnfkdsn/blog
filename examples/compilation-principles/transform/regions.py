"""Chapter 9. One pure value per definition. Operands and returns are ordered."""
from collections import deque
from graphlib import CycleError, TopologicalSorter
from itertools import combinations

# The add makes t, the row maximum makes m, the subtraction makes y.
ROW = {"t": ("x", "b"), "m": ("t",), "y": ("t", "m")}


def uses(ops, returns):
    return [(value, user, slot)
            for user, args in [*ops.items(), ("return", returns)]
            for slot, value in enumerate(args)]


def _members(ops, region):
    """An iterable of names. "ab" means a and b, ("ab",) names one vertex."""
    members = frozenset(region)
    if not members or "return" in ops or any(v not in ops for v in members):
        raise ValueError("bad region")
    return members


def interface(ops, returns, region):
    """Assume a topological listing. Values absent from ops are parameters."""
    region = _members(ops, region)
    incoming, outgoing = {}, []
    for value, user, slot in uses(ops, returns):
        if user in region and value not in region:
            incoming[value] = None
        if value in region and user not in region:
            outgoing.append((value, user, slot))
    wanted = {v for v, _, _ in outgoing}
    return tuple(incoming), tuple(v for v in ops if v in wanted), outgoing


def excursion(ops, region):
    """A shortest path leaving the group and returning. Original graph is a DAG."""
    region = _members(ops, region)
    users = {v: [] for v in ops}
    for v, args in ops.items():
        for u in args:
            if u in ops:
                users[u].append(v)
    parent, todo = {}, deque()
    for u in ops:
        if u in region:
            for v in users[u]:
                if v not in region and v not in parent:
                    parent[v] = u
                    todo.append(v)
    while todo:
        u = todo.popleft()
        for v in users[u]:
            if v in region:
                path = [v, u]
                while path[-1] not in region:
                    path.append(parent[path[-1]])
                return tuple(reversed(path))
            if v not in parent:
                parent[v] = u
                todo.append(v)
    return ()


def schedule(ops, groups):
    """Contract disjoint sets simultaneously. CycleError includes a closed walk."""
    owner = {v: v for v in ops}
    taken = set()
    for name, region in groups.items():
        members = _members(ops, region)
        if name in ops or not taken.isdisjoint(members):
            raise ValueError("bad grouping")
        taken.update(members)
        for v in members:
            owner[v] = name
    preds = {label: {} for label in owner.values()}
    for v, args in ops.items():
        for u in args:
            if u in ops and owner[u] != owner[v]:
                preds[owner[v]][owner[u]] = None
    return tuple(TopologicalSorter(preds).static_order())


def report():
    for k in (1, 2, 3):
        for group in combinations(ROW, k):
            for returns in (("y",), ("y", "t")):
                args, out, _ = interface(ROW, returns, group)
                path = excursion(ROW, group)
                try:
                    order = schedule(ROW, {"G": group})
                    assert not path
                    decision = " -> ".join(order)
                except CycleError:
                    assert path
                    decision = "cycle via " + " -> ".join(path)
                print("".join(group), "".join(returns), "G", args, "->", out, decision)
    split = {"t0": ("x", "b"), "m": ("t0",), "t1": ("x", "b"), "y": ("t1", "m")}
    print("copy", schedule(split, {"G": ("t1", "y")}))
    two = {"a": (), "b": ("a",), "c": (), "d": ("c",)}
    groups = {"P": ("a", "d"), "Q": ("b", "c")}
    for key in groups:
        print("alone", schedule(two, {key: groups[key]}))
    try:
        schedule(two, groups)
    except CycleError:
        print("together: cycle")


if __name__ == "__main__":
    report()
