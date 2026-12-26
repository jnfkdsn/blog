"""Pointwise may-target sets for a CFG of individual named pointer cells.

Each successor can be taken. No allocation, summaries, null or calls. A read
of an uninitialized cell stops that run. Track only normally continuing runs.
"""
from collections import defaultdict, deque
from cells import concrete, names
from inclusion import scan


def example(*, bypass=False, peel=False):
    # In the basic graph the first visit to H necessarily writes a.
    # B changes p for every later visit. I makes the first visit distinct.
    entry = (("&", "a", "old"), ("&", "b", "old"), ("&", "p", "a"),
             ("&", "v", "seed"), ("&", "w", "mark"), ("write", "p", "v"))
    loop = (("write", "p", "w"),), ("Z", "B")
    first = "I" if peel else "H"
    graph = {
        "A": (entry, (first, "B") if bypass else (first,)),
        "H": loop,
        "B": ((("&", "p", "b"),), ("H",)),
        "Z": ((("=", "x", "a"),), ()),
    }
    if peel:
        graph["I"] = loop
    return graph


def straight(graph):
    """The multiset of statements used by flow-insensitive inclusion."""
    return [s for block, _ in graph.values() for s in block]


def prepare(graph):
    """Materialize each block once, before validation or dataflow consumes it."""
    graph = {b: (tuple(tuple(s) for s in block), tuple(succ))
             for b, (block, succ) in graph.items()}
    for _, succ in graph.values():
        if any(b not in graph for b in succ):
            raise ValueError("unknown successor")
    code = straight(graph)
    if "A" not in graph or any(op == "new" for op, _, _ in code):
        raise ValueError("entry A and individual named cells only")
    return graph, names(code)


def join(left, right):
    # None denotes no incoming normal path. The entry has all *empty rows*.
    if left is None:
        return right
    if right is None:
        return left
    return {x: left[x] | right[x] for x in left}


def step(state, stmt):
    """Return a fresh table. Evaluate all operands in the pre-state."""
    op, x, y = stmt
    if op == "&":
        value = frozenset([y])
    elif op == "read":
        value = frozenset().union(*(state[o] for o in state[y]))
    elif op in ("=", "write"):
        value = state[y]
    else:
        raise ValueError(op)
    dest = state[x] if op == "write" else {x}
    if not value or not dest:
        return None
    after = state.copy()
    for cell in dest:
        after[cell] = value if len(dest) == 1 else state[cell] | value
    return after


def solve(graph, trace=None):
    graph, cells = prepare(graph)
    incoming = dict.fromkeys(graph)
    outgoing = dict.fromkeys(graph)
    incoming["A"] = {n: frozenset() for n in cells}
    work = deque(["A"])
    while work:
        b = work.popleft()
        block, succ = graph[b]
        state = incoming[b]
        for stmt in block:
            state = step(state, stmt)
            if state is None:
                break
        if trace is not None:
            trace.append((b, incoming[b], state))
        if state == outgoing[b]:
            continue
        outgoing[b] = state
        for target in succ:
            result = join(incoming[target], state)
            if result != incoming[target]:
                incoming[target] = result
                work.append(target)
    return incoming, outgoing


def explore(graph):
    """Exact, finite-state comparison for tiny graphs. Replay one prefix per
    distinct (block, concrete input memory) using the original interpreter.
    """
    graph, cells = prepare(graph)
    work = deque([("A", (), {})])
    seen = set()
    after = defaultdict(list)
    while work:
        b, prefix, mem = work.popleft()
        key = b, tuple(mem.get(x) for x in cells)
        if key in seen:
            continue
        seen.add(key)
        block, succ = graph[b]
        code = prefix + tuple(block)
        trace = list(concrete(code))
        if len(trace) != len(code):
            continue
        out = trace[-1] if trace else {}
        after[b].append(out)
        work.extend((target, code, out) for target in succ)
    return after


def show(xs):
    return "{" + ",".join(sorted(xs)) + "}"


if __name__ == "__main__":
    for name, graph in [("base", example()), ("bypass", example(bypass=True)),
                        ("peeled", example(peel=True))]:
        log = []
        _, result = solve(graph, log)
        print(name)
        for b, before, after in log:
            if b in ("H", "I"):
                print(" ", b, "p", show(before["p"]),
                      "strong" if len(before["p"]) == 1 else "weak",
                      *(x + " " + show(before[x]) + " -> " + show(after[x]) for x in ("a", "b")))
        actual = {state["x"] for state in explore(graph)["Z"]}
        global_set = scan(straight(graph))[0]["x"]
        local_set = result["Z"]["x"]
        if not actual <= local_set <= global_set:
            raise AssertionError(name)
        print("  x: inclusion", show(global_set), "flow", show(local_set), "concrete", show(actual))
