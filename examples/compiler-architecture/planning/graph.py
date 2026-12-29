"""Uses, incremental demand, and contracting candidate regions of pure DAGs."""
from collections import Counter, deque
from graphlib import TopologicalSorter, CycleError
from itertools import combinations, product

# One result per node. H stands for the output of the shared upstream layer.
GRAPH = {"H": (), "P": ("H",), "Q": ("H",), "R": ("P", "Q"), "T": ("H", "H")}


def rebuild(graph, returns):
    """Recompute from all observable roots, including duplicated return slots."""
    count = Counter(returns)
    for node in reversed(list(TopologicalSorter(graph).static_order())):
        if count[node]:
            count.update(graph[node])
    return +count


def update(graph, count, before, after):
    """Only the return list changes. Edges and operations remain fixed."""
    delta = Counter(after)
    delta.subtract(before)
    work = deque((v, n) for v, n in delta.items() if n)
    count = count.copy()
    trace = []
    while work:
        v, n = work.popleft()
        old = count[v]
        count[v] += n
        assert count[v] >= 0
        trace.append((v, old, count[v]))
        # A live operation reads each of its operands once in the use graph.
        if (old > 0) != (count[v] > 0):
            work.extend((x, 1 if count[v] else -1) for x in graph[v])
    return +count, trace


def interface(graph, region, returns):
    inputs = {v for u in region for v in graph[u] if v not in region}
    outside = {v for u in graph if u not in region for v in graph[u]}
    return inputs, region & (outside | set(returns))


def contract(graph, groups):
    """Require a partition, then test whether regions can execute atomically."""
    flat = [v for group in groups for v in group]
    if any(not group for group in groups) or Counter(flat) != Counter(graph.keys()):
        raise ValueError("not an exact cover")
    owner = {v: i for i, group in enumerate(groups) for v in group}
    pred = {i: set() for i in range(len(groups))}
    for node, args in graph.items():
        for x in args:
            if owner[x] != owner[node]:
                pred[owner[node]].add(owner[x])
    try:
        return list(TopologicalSorter(pred).static_order())
    except CycleError:
        return None


def main():
    returns = ("R",)
    current = rebuild(GRAPH, returns)
    print(returns, sorted(current.items()))
    for target in [("R", "H"), ("R", "T"), ("P",), ("P","P")]:
        current, trace = update(GRAPH, current, returns, target)
        assert current == rebuild(GRAPH, target)
        print(target, trace, "H uses", current["H"])
        returns = target
    lists = [ret for n in range(4) for ret in product(GRAPH, repeat=n)]
    for before in lists:
        old = rebuild(GRAPH, before)
        for after in lists:
            assert update(GRAPH, old, before, after)[0] == rebuild(GRAPH, after)
    print("return changes", len(lists)**2, "agree with recomputation")

    diamond = {v: GRAPH[v] for v in "HPQR"}
    for k in range(2, 5):
        for names in combinations(diamond, k):
            region = set(names)
            external, outputs = interface(diamond, region, ["R"])
            order = contract(diamond, [region] + [{n} for n in diamond if n not in region])
            print("".join(names), "in", "".join(sorted(external)), "out", "".join(sorted(outputs)),
                  "cycle" if order is None else "acyclic")
    cross = {"A": (), "B": (), "C": ("A", "B"), "D": ("A", "B")}
    assert contract(cross, [{"A","C"}, {"B"}, {"D"}]) is not None
    assert contract(cross, [{"B","D"}, {"A"}, {"C"}]) is not None
    assert contract(cross, [{"A","C"}, {"B","D"}]) is None
    print("two individually safe contractions form a cycle")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    main()
